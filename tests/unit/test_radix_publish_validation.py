"""CPU 回归：发布前缀时不能共享失效或内容不符的 KV 块。"""

import unittest
from unittest.mock import patch

from src.data import KVManager, Sequence
from src.data.prefix import radix_index


class RadixPublishValidationTests(unittest.TestCase):
    def setUp(self):
        self.kv = KVManager(num_blocks=16, block_size=2, prefix_backend="radix")
        self.pool = self.kv.blocks
        self.index = self.kv.index

    def allocate(self, tokens):
        seq = Sequence.from_prompt(tokens, block_size=2)
        self.kv.allocate(seq)
        return seq

    def assert_private(self, seq, block_table):
        self.assertEqual(seq.block_table, block_table)
        for i, bid in enumerate(block_table):
            self.assertIn(bid, self.pool.used_ids)
            self.assertEqual(self.pool.blocks[bid].ref_count, 1)
            self.assertEqual(self.pool.blocks[bid].token_ids, seq.block_token_ids(i))

    def test_hash_collision_preserves_private_blocks_and_existing_owner(self):
        # 只替换哈希函数以稳定制造碰撞；树、块池、发布和回收均使用真实实现。
        with patch.object(radix_index, "compute_block_hash", return_value=7):
            owner = self.allocate([1, 2])
            request = self.allocate([3, 4])
            self.index.publish(owner, 1, self.pool)
            owner_bid = owner.block_table[0]
            node = self.index._seq_node[owner.seq_id]
            private = list(request.block_table)
            self.assertEqual(self.index.match(request, self.pool), [])

            self.index.publish(request, 1, self.pool)

            self.assert_private(request, private)
            self.assertEqual(self.pool.blocks[owner_bid].token_ids, [1, 2])
            self.assertEqual(self.pool.blocks[owner_bid].ref_count, 1)
            self.assertEqual(node.ref_count, 1)
            self.assertNotIn(request.seq_id, self.index._seq_node)
            self.kv.deallocate(request)
            self.assertEqual(self.index.match(owner, self.pool), [owner_bid])
            self.assertEqual(node.ref_count, 1)

    def test_freed_block_is_not_resurrected_even_with_matching_metadata(self):
        owner = self.allocate([1, 2])
        request = self.allocate([1, 2])
        self.index.publish(owner, 1, self.pool)
        stale_bid = owner.block_table[0]
        h = self.pool.blocks[stale_bid].hash
        self.index.release_seq(owner.seq_id)
        # 模拟索引未失效、CPU 元数据残留，但物理块已经回到 free 的情况。
        self.pool.release_to_cached_or_free(stale_bid, keep_cached=False)
        self.pool.blocks[stale_bid].update(h, [1, 2])
        private = list(request.block_table)

        self.index.publish(request, 1, self.pool)

        self.assert_private(request, private)
        self.assertIn(stale_bid, self.pool.free_ids)
        self.assertNotIn(stale_bid, self.pool.used_ids)
        self.assertEqual(self.pool.blocks[stale_bid].ref_count, 0)
        self.assertNotIn(request.seq_id, self.index._seq_node)

    def test_overwritten_block_is_not_shared(self):
        owner = self.allocate([1, 2])
        request = self.allocate([1, 2])
        self.index.publish(owner, 1, self.pool)
        stale_bid = owner.block_table[0]
        h = self.pool.blocks[stale_bid].hash
        self.index.release_seq(owner.seq_id)
        # 模拟块被重新用于其他内容，而旧树映射仍在。
        self.pool.blocks[stale_bid].update(h + 1, [8, 9])
        private = list(request.block_table)

        self.index.publish(request, 1, self.pool)

        self.assert_private(request, private)
        self.assertEqual(self.pool.blocks[stale_bid].token_ids, [8, 9])
        self.assertEqual(self.pool.blocks[stale_bid].ref_count, 1)
        self.assertNotIn(request.seq_id, self.index._seq_node)

    def test_invalid_block_ids_are_rejected_by_match_and_publish(self):
        for invalid_bid in (-1, len(self.pool.blocks)):
            with self.subTest(block_id=invalid_bid):
                self.setUp()
                owner = self.allocate([1, 2])
                request = self.allocate([1, 2])
                self.index.publish(owner, 1, self.pool)
                node = self.index._seq_node[owner.seq_id]
                node.value = (invalid_bid,)
                private = list(request.block_table)

                self.assertEqual(self.index.match(request, self.pool), [])
                self.index.publish(request, 1, self.pool)

                self.assert_private(request, private)
                self.assertEqual(node.ref_count, 1)
                self.assertNotIn(request.seq_id, self.index._seq_node)

    def test_incremental_collision_preserves_previous_pin(self):
        with patch.object(radix_index, "compute_block_hash", return_value=7):
            owner = self.allocate([1, 2, 3, 4])
            self.index.publish(owner, 2, self.pool)
            request = self.allocate([1, 2, 5, 6])
            previous = self.index._seq_node[request.seq_id]
            previous_refs = previous.ref_count
            block_table = list(request.block_table)

            self.index.publish(request, 2, self.pool, start=1)

            self.assertEqual(request.block_table, block_table)
            self.assertIs(self.index._seq_node[request.seq_id], previous)
            self.assertEqual(previous.ref_count, previous_refs)
            self.assertEqual(self.pool.blocks[block_table[1]].token_ids, [5, 6])
            self.assertEqual(self.pool.blocks[block_table[1]].ref_count, 1)
            self.kv.deallocate(request)
            self.assertEqual(previous.ref_count, previous_refs - 1)
            self.assertEqual(self.index.match(owner, self.pool), owner.block_table)

    def test_valid_used_blocks_are_shared_without_leaking_references(self):
        owner = self.allocate([1, 2])
        request = self.allocate([1, 2])
        duplicate = request.block_table[0]
        self.index.publish(owner, 1, self.pool)

        self.index.publish(request, 1, self.pool)
        self.index.publish(request, 1, self.pool)

        shared = owner.block_table[0]
        node = self.index._seq_node[owner.seq_id]
        self.assertEqual(request.block_table, [shared])
        self.assertIn(duplicate, self.pool.free_ids)
        self.assertEqual(self.pool.blocks[shared].ref_count, 2)
        self.assertEqual(node.ref_count, 2)
        self.kv.deallocate(owner)
        self.assertEqual(node.ref_count, 1)
        self.kv.deallocate(request)
        self.assertEqual(node.ref_count, 0)
        self.assertEqual(self.pool.blocks[shared].ref_count, 0)
        self.assertIn(shared, self.pool.cached_ids)

    def test_valid_cached_blocks_are_shared(self):
        owner = self.allocate([1, 2])
        request = self.allocate([1, 2])
        self.index.publish(owner, 1, self.pool)
        shared = owner.block_table[0]
        self.kv.deallocate(owner)
        self.assertIn(shared, self.pool.cached_ids)

        self.index.publish(request, 1, self.pool)

        self.assertEqual(request.block_table, [shared])
        self.assertIn(shared, self.pool.used_ids)
        self.assertNotIn(shared, self.pool.cached_ids)
        self.assertEqual(self.pool.blocks[shared].ref_count, 1)
        self.assertEqual(self.index._seq_node[request.seq_id].ref_count, 1)

    def test_valid_prefix_and_new_tail_are_both_published(self):
        owner = self.allocate([1, 2])
        request = self.allocate([1, 2, 3, 4])
        tail = request.block_table[1]
        self.index.publish(owner, 1, self.pool)

        self.index.publish(request, 2, self.pool)

        self.assertEqual(request.block_table, [owner.block_table[0], tail])
        self.assertEqual(self.index.match(request, self.pool), request.block_table)
        self.assertEqual(self.pool.blocks[owner.block_table[0]].ref_count, 2)
        self.assertEqual(self.pool.blocks[tail].ref_count, 1)


if __name__ == "__main__":
    unittest.main()

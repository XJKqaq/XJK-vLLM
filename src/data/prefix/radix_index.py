from __future__ import annotations

from typing import TYPE_CHECKING

from .hash_util import compute_block_hash
from .radix_tree import RadixTree

if TYPE_CHECKING:
    from ..block_manager import BlockManager
    from ..sequence import Sequence

# ==============================================================================
# 前缀索引：把链式块哈希插进压缩 radix 树，值为逻辑页号。
#
# 比 HashPrefixIndex 能共享任意公共前缀。活着的序列 pin 树上的节点，
# 没人引用的叶子才能被 BlockManager 挤掉。
# ==============================================================================


class RadixPrefixIndex:
    def __init__(self) -> None:
        self.tree = RadixTree()
        self._seq_node: dict[int, object] = {}

    def _block_hashes(self, seq: Sequence, n: int) -> list[int]:
        h = -1
        out: list[int] = []
        for i in range(n):
            h = compute_block_hash(seq.block_token_ids(i), h)
            out.append(h)
        return out

    @staticmethod
    def _is_valid_block(
        bid: int, h: int, token_ids: list[int], pool: BlockManager
    ) -> bool:
        if not 0 <= bid < len(pool.blocks):
            return False
        if bid not in pool.used_ids and bid not in pool.cached_ids:
            return False
        # 树只比较哈希；块池状态和原始 token 才能确认物理块仍有效、内容一致。
        block = pool.blocks[bid]
        return block.hash == h and block.token_ids == token_ids

    def match(self, seq: Sequence, pool: BlockManager) -> list[int]:
        n_full = seq.num_full_blocks()
        if n_full <= 0:
            return []
        key = self._block_hashes(seq, n_full)
        cached_ids, _ = self.tree.match_prefix(key)
        hit: list[int] = []
        for i, bid in enumerate(cached_ids):
            if i >= n_full:
                break
            toks = seq.block_token_ids(i)
            if not self._is_valid_block(bid, key[i], toks, pool):
                break
            hit.append(bid)
        return hit

    def publish(
        self,
        seq: Sequence,
        num_full_blocks: int,
        pool: BlockManager,
        *,
        start: int = 0,
    ) -> None:
        if num_full_blocks <= start:
            return
        h = -1
        if start > 0:
            h = pool.blocks[seq.block_table[start - 1]].hash
            if h == -1:
                start = 0
        for i in range(start, num_full_blocks):
            bid = seq.block_table[i]
            toks = seq.block_token_ids(i)
            h = compute_block_hash(toks, h)
            pool.blocks[bid].update(h, toks)

        key = [pool.blocks[seq.block_table[i]].hash for i in range(num_full_blocks)]
        value = list(seq.block_table[:num_full_blocks])
        tree_ids, _ = self.tree.match_prefix(key)
        for i, bid in enumerate(tree_ids):
            if not self._is_valid_block(bid, key[i], seq.block_token_ids(i), pool):
                # 失效映射或碰撞：保留私有 KV 和旧 pin，跳过本次发布。
                # 必须先检查再 insert，避免插入后引用错误节点或释放仍需使用的块。
                return
        matched_len, last = self.tree.insert(key, value)

        if matched_len > 0:
            for i in range(min(matched_len, len(tree_ids), num_full_blocks)):
                old_bid = seq.block_table[i]
                new_bid = tree_ids[i]
                if old_bid == new_bid:
                    continue
                # 已有公共前缀改用树的共享物理块，释放本请求重复占的块并增加共享页引用。
                pool.release_hit(old_bid)
                pool.acquire_hit(new_bid)
                seq.block_table[i] = new_bid

        old = self._seq_node.pop(seq.seq_id, None)
        if old is not None:
            self.tree.dec_ref(old)  # type: ignore[arg-type]
        self.tree.inc_ref(last)
        self._seq_node[seq.seq_id] = last

    def invalidate(self, block_id: int, pool: BlockManager) -> None:
        del pool
        self.tree.detach_leaf_for_block(block_id)

    def release_seq(self, seq_id: int) -> None:
        node = self._seq_node.pop(seq_id, None)
        if node is not None:
            self.tree.dec_ref(node)  # type: ignore[arg-type]

    def pin_match(self, seq: Sequence, num_cached: int) -> None:#pin_match 在allocate调用 建立对已有前缀的保护，publish 在后处理中调用 随前缀增长更新保护范围。
        """allocate 命中前缀后钉住对应节点，避免页还在用就被 evict。"""
        if num_cached <= 0:
            return
        key = self._block_hashes(seq, num_cached)
        _ids, node = self.tree.match_prefix(key)
        old = self._seq_node.pop(seq.seq_id, None)
        if old is not None:
            self.tree.dec_ref(old)  # type: ignore[arg-type]
        self.tree.inc_ref(node)
        self._seq_node[seq.seq_id] = node

    def reclaim_pages(self, num_pages: int, pool: BlockManager) -> list[int]:
        """丢掉没人引用的冷叶子，返回可以送回 free 的页。一片叶子上的页必须一起走。"""
        if num_pages <= 0:
            return []
        out: list[int] = []
        guard = 0
        while len(out) < num_pages and guard < 64:
            guard += 1
            freed = self.tree.evict(max(1, num_pages - len(out)))
            # 按冷叶节点整体驱逐，可能一次返回超过请求数量的物理块号。
            if not freed:
                break
            for bid in freed:
                if bid in pool.cached_ids:
                    out.append(bid)
        return out

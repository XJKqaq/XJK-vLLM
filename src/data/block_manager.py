from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

# ==============================================================================
# 逻辑页池：free / used / cached。
# 
# KVManager 通过本类给 Sequence.block_table 发页号。
# 页号与 compute/kv_pool.py 里 GPU 张量的 block 下标一一对应，这里不碰 CUDA。
# ==============================================================================


@dataclass
class Block:
    ref_count: int = 0
    hash: int = -1
    token_ids: list[int] = field(default_factory=list)

    def update(self, h: int, token_ids: list[int]) -> None:
        self.hash = h
        self.token_ids = list(token_ids)

    def clear_meta(self) -> None:
        self.hash = -1
        self.token_ids = []

    def reset(self) -> None:
        self.ref_count = 1
        self.clear_meta()


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block() for _ in range(num_blocks)]
        self.free_ids: deque[int] = deque(range(num_blocks))
        self.used_ids: set[int] = set()
        # 前缀命中后暂时留下的页；最旧的在队头，缺页时先赶走。
        self.cached_ids: OrderedDict[int, None] = OrderedDict()
        self.on_evict: Callable[[int], None] | None = None #调用radix_index的invalidate 块池自行选择一个 cached 块驱逐时，通知索引失效。
        # 发生在没有配置 reclaim_fn，或它未能腾出 free 块时。块池选择最旧 cached 块，先调用 index.invalidate() 删除映射，再清除块元数据、转为 free。
        self.reclaim_fn: Callable[[int], list[int]] | None = None #radixPrefixIndex.reclaim_pages() 摘冷叶子
        #没有 free 块时，优先让 Radix 树选择回收对象。
    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    @property
    def num_cached(self) -> int:
        return len(self.cached_ids)

    @property
    def available_slots(self) -> int:
        return len(self.free_ids) + len(self.cached_ids)

    def allocate_fresh(self) -> int: #这个vllm不抢用used
        if not self.free_ids:
            self._ensure_free_page()
        bid = self.free_ids.popleft()
        block = self.blocks[bid]
        block.reset()
        # 分配仅改变 CPU 账本；GPU KV 内容不会清零，后续写入 slot 才覆盖旧值。
        self.used_ids.add(bid)
        return bid

    def _ensure_free_page(self) -> None:
        if self.free_ids:
            return
        if self.reclaim_fn is not None and self.cached_ids:
            for bid in self.reclaim_fn(1):
                self._take_cached_to_free(bid, notify=False)
            if self.free_ids:
                return
            #reclaim_fn 回收失败，不代表块池没有 cached 块，而是树中没有找到可回收的 cached 块。
            #树也不一定收录所有 cached 块。因为修复后的 publish()会检查hash一致的block是否token也一致，如果不一致，因为radixtree节点只看hash，不能存两个hash值一致的节点 就会拒绝共享。新块就会跳过登记，树中没有它的映射
        if not self.cached_ids:
            raise RuntimeError("KV block pool exhausted")
        bid = next(iter(self.cached_ids))
        self._evict_cached(bid)

    def _take_cached_to_free(self, bid: int, *, notify: bool) -> None:#notify=True：块池主动驱逐 cached 块，需要通知索引，让旧映射失效。
        if bid not in self.cached_ids: #notify=False：Radix 树已经通过 reclaim_pages() 移除了节点，只需更新块池，避免重复通知。
            return
        if notify and self.on_evict is not None:
            self.on_evict(bid)
        self.cached_ids.pop(bid, None)
        self.blocks[bid].ref_count = 0
        self.blocks[bid].clear_meta()
        self.free_ids.append(bid)

    def _evict_cached(self, bid: int) -> None:
        self._take_cached_to_free(bid, notify=True)

    def reclaim_cached(self, bid: int) -> None:
        self.cached_ids.pop(bid, None)
        try:
            self.free_ids.remove(bid)
        except ValueError:
            pass
        self.used_ids.add(bid)
        self.blocks[bid].ref_count = 1

    def acquire_hit(self, bid: int) -> None:
        """前缀命中：used 则 ref+1，cached 拉回 used，否则从 free 领走。"""
        if bid in self.used_ids:
            # 活跃请求可共享完整前缀块；最后一个引用释放前，物理页不能被重新分配。
            self.blocks[bid].ref_count += 1
        elif bid in self.cached_ids:
            self.reclaim_cached(bid)
        else:
            self.free_ids.remove(bid)
            self.blocks[bid].ref_count = 1
            self.used_ids.add(bid)

    def release_hit(self, bid: int) -> None:
        block = self.blocks[bid]
        block.ref_count -= 1
        if block.ref_count == 0:
            self.used_ids.discard(bid)
            block.clear_meta()
            self.cached_ids.pop(bid, None)
            self.free_ids.append(bid)

    def touch_cached(self, bid: int) -> None:
        if bid in self.cached_ids:
            self.cached_ids.move_to_end(bid)

    def release_to_cached_or_free(self, bid: int, *, keep_cached: bool) -> None:
        block = self.blocks[bid]
        block.ref_count -= 1
        if block.ref_count > 0:
            return
        self.used_ids.discard(bid)
        if keep_cached and block.hash != -1:
            # 完整且已发布的块才保留 KV 值；未写满的尾块不能作为前缀复用。
            self.cached_ids[bid] = None
            self.cached_ids.move_to_end(bid)
        else:
            block.clear_meta()
            self.cached_ids.pop(bid, None)
            self.free_ids.append(bid)

    def can_append(self, seq) -> bool:
        need_new = len(seq) % self.block_size == 1
        return (not need_new) or self.available_slots >= 1

    def may_append(self, seq) -> None:
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self.allocate_fresh())

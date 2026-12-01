"""Bounded bf16 transformer residency with one-block CUDA prefetch.

CPU copies remain authoritative. Cached blocks survive denoising steps; streamed
blocks release their CUDA tensors after use. The cache is released for encoding.
"""
import math

GIB = 1024 ** 3


def cache_plan(sizes, target_bytes, baseline_bytes, workspace_bytes):
    """Reserve workspace and two streaming blocks before selecting cached blocks."""
    budget = max(0, target_bytes - baseline_bytes - workspace_bytes - 2 * max(sizes, default=0))
    selected = []
    for i, size in enumerate(sizes):
        if size <= budget:
            selected.append(i)
            budget -= size
    return selected


class TransformerCache:
    def __init__(self, transformer, target_gib=14.0, workspace_gib=2.0):
        import torch
        if not math.isfinite(target_gib) or target_gib <= 0:
            raise ValueError("FLUX2_VRAM_GB must be finite and positive")
        if not math.isfinite(workspace_gib) or workspace_gib < 0:
            raise ValueError("FLUX2_WORKSPACE_GB must be finite and nonnegative")
        self.torch = torch
        self.blocks = list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks)
        self.cpu = []
        for block in self.blocks:
            tensors = list(block.parameters()) + list(block.buffers())
            self.cpu.append([(tensor, tensor.detach().cpu()) for tensor in tensors])
        # Everything outside the two block lists is small and stays on CUDA.
        for name, child in transformer.named_children():
            if name not in {"transformer_blocks", "single_transformer_blocks"}:
                child.to("cuda")
        for tensor in list(transformer.parameters(recurse=False)) + list(transformer.buffers(recurse=False)):
            tensor.data = tensor.data.to("cuda")
        free, total = torch.cuda.mem_get_info()
        target = min(int(target_gib * GIB), total - GIB)
        sizes = [sum(t.numel() * t.element_size() for _, t in entries) for entries in self.cpu]
        self.selected = set(cache_plan(sizes, target, total - free, int(workspace_gib * GIB)))
        self.cached_bytes = sum(sizes[i] for i in self.selected)
        self.target_bytes = target
        self.stream = torch.cuda.Stream()
        self.loaded = set()
        self.pending = set()
        self.handles = [transformer.register_forward_pre_hook(self._begin)]
        for i, block in enumerate(self.blocks):
            self.handles.append(block.register_forward_pre_hook(self._pre(i)))
            self.handles.append(block.register_forward_hook(self._post(i)))
        self.warm()

    def close(self):
        """Remove this cache before changing the transformer's LoRA parameters."""
        self.release()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _upload(self, i):
        if i in self.loaded:
            return
        with self.torch.cuda.stream(self.stream):
            for tensor, cpu in self.cpu[i]:
                tensor.data = cpu.to("cuda", non_blocking=True)
        self.loaded.add(i)
        self.pending.add(i)

    def _wait(self, i):
        if i in self.pending:
            current = self.torch.cuda.current_stream()
            current.wait_stream(self.stream)
            for tensor, _ in self.cpu[i]:
                tensor.data.record_stream(current)
            self.pending.remove(i)

    def warm(self):
        for i in sorted(self.selected):
            self._upload(i)
        for i in sorted(self.selected):
            self._wait(i)

    def release(self):
        # Also restores partially prefetched blocks after a failed generation.
        self.torch.cuda.synchronize()
        for i in self.loaded:
            for tensor, cpu in self.cpu[i]:
                tensor.data = cpu
        self.loaded.clear()
        self.pending.clear()
        self.torch.cuda.empty_cache()

    def _begin(self, module, args):
        self.warm()
        first = next((i for i in range(len(self.blocks)) if i not in self.selected), None)
        if first is not None:
            self._upload(first)

    def _pre(self, i):
        def before(module, args):
            self._upload(i)
            self._wait(i)
            # Cached blocks do not consume the streaming window.
            if i not in self.selected:
                following = next((j for j in range(i + 1, len(self.blocks)) if j not in self.selected), None)
                if following is not None:
                    self._upload(following)
        return before

    def _post(self, i):
        def after(module, args, output):
            if i not in self.selected:
                for tensor, cpu in self.cpu[i]:
                    tensor.data = cpu
                self.loaded.discard(i)
            return output
        return after

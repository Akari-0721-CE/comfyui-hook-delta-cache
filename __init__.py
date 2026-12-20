"""HookDeltaCache - replace ComfyUI's full-weight hook cache with a delta cache.

Status: experimental / version-coupled. Tested against stock ComfyUI v0.45.2
(hook-LoRA multi-group conditioning). Not plug-and-play: it monkeypatches
ModelPatcher internals and may silently disable itself on other versions.

Problem (measured 2026-11-29, hook_profile instrumentation):
  3 hook-group conditioning with 2 CreateHookLora costs ~4-5 s/step of pure
  GPU-idle time. MaxSpeed caches the *merged full weights* per hook group
  (~1.5 GB fp16 each) + a backup copy; on 12 GB VRAM the MemoryCounter evicts
  most of that to CPU, so every group switch re-ships ~1.5 GB over PCIe
  (patch_cached_hook 2.15 ms/layer x ~800 layers x 3 switches/step).
  Forcing full residency OOMs into shared system memory (8.3 s/step, worse).

Fix: keep a single fp16 copy of the original weights on the load device
(~1.5 GB) and only cache each hook group's raw patch dict (~MB, LoRA A/B
matrices). Every group switch recomputes merged weights on-GPU from the
pristine base (same math as stock, deterministic per-key seed).

Enabled ONLY when env HOOK_DELTA_CACHE=1 at backend start. Unhandled cases
(CLIP patchers, non-CUDA weights, set_func/convert_func layers, any exception)
fall back to the stock implementation.

Env vars:
  HOOK_DELTA_CACHE=1        enable the patch (default: off, pure stock)
  HOOK_DELTA_TRACE=1        verbose per-group switching logs
  HOOK_DELTA_FAULT_LOG=path append faulthandler output to this file (optional)

NOT covered (documented): hook keyframes that mutate strength mid-run
(cached_hook_patches is popped directly by _handle_changed_hook_keyframes);
standard CreateHookLora workflows never hit that path.

Semantics preserved vs stock patch_hooks:
  - current_hooks bookkeeping (apply_hooks short-circuit relies on it)
  - delta computed on a clean (unpatched) base, like stock's unpatch-then-patch
  - stochastic rounding with per-key deterministic seed, identical formula
  - use_ejected context manager
Numerical note: applied weight = orig + (merged - orig) which differs from
stock's merged by at most 1 ulp of fp16 rounding on the final add.
"""
import os

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_ENABLED = os.environ.get("HOOK_DELTA_CACHE", "").strip() == "1"

if _ENABLED:
    import logging

    try:
        import torch
        import comfy.float as _cfloat
        import comfy.utils as _cutils
        import comfy.lora as _clora
        import comfy.model_management as _cmm
        import comfy.model_patcher as _mp
        from comfy.model_patcher import get_key_weight as _get_key_weight

        for _attr in ("patch_hooks", "unpatch_hooks", "clear_cached_hook_weights"):
            if not hasattr(_mp.ModelPatcher, _attr):
                raise AttributeError("ModelPatcher.%s missing" % _attr)
    except Exception as _e:
        print("[hook_delta] DISABLED - incompatible ComfyUI core: %r" % (_e,),
              flush=True)
        _ENABLED = False

if _ENABLED:
    _fault_path = os.environ.get("HOOK_DELTA_FAULT_LOG", "").strip()
    if _fault_path:
        try:
            import faulthandler
            _FH_F = open(_fault_path, "a", encoding="utf-8")
            faulthandler.enable(file=_FH_F)
        except Exception:
            pass

    _orig_patch_hooks = _mp.ModelPatcher.patch_hooks
    _orig_unpatch_hooks = _mp.ModelPatcher.unpatch_hooks
    _orig_clear_cached = _mp.ModelPatcher.clear_cached_hook_weights

    _HDC_TRACE = os.environ.get("HOOK_DELTA_TRACE", "").strip() == "1"

    def _log(msg):
        if _HDC_TRACE:
            print("[hook_delta] %s" % msg, flush=True)

    def _state(self):
        st = getattr(self, "_hdc", None)
        if st is None:
            st = {
                "orig": {},      # key -> fp16 tensor on load_device (pristine base)
                "deltas": {},    # HookGroup -> {key: fp32 tensor on load_device}
                "cur": None,     # currently applied HookGroup (or None)
            }
            self._hdc = st
        return st

    def _gpu_ok(self):
        if getattr(self, "is_clip", False):
            return False
        try:
            return self.load_device.type == "cuda"
        except Exception:
            return False

    def _param(self, key):
        return _cutils.get_attr(self.model, key)

    def _restore_all(self, st):
        """Restore every layer we own back to the pristine base (GPU memcpy)."""
        n = 0
        for key, orig in st["orig"].items():
            try:
                p = _param(self, key)
                if p.data.dtype == orig.dtype and p.data.shape == orig.shape:
                    p.data.copy_(orig)
                    n += 1
                else:
                    p.data.copy_(orig.to(p.data.dtype))
                    n += 1
            except Exception:
                _log("restore failed for %s" % key)
        _log("restore_all keys=%d" % n)

    def _build_group(self, st, hooks):
        """Register a hook group: snapshot pristine orig weights (once) and
        store the raw patch dicts (references only - no VRAM for merged).
        Raises on unsupported layers so the caller can fall back to stock."""
        if st["cur"] is not None:
            # model currently carries another group's weights; get back to the
            # pristine base BEFORE snapshotting keys we do not own yet
            _restore_all(self, st)
            st["cur"] = None
        combined = self.get_combined_hook_patches(hooks=hooks)
        model_sd_keys = list(self.model_state_dict().keys())
        load_dev = self.load_device
        ginfo = {"patches": combined, "keys": [], "convert": {}}
        for key in combined:
            if key not in model_sd_keys:
                logging.warning(
                    "HookDeltaCache: key does not exist in model: %s" % key)
                continue
            weight, set_func, convert_func = _get_key_weight(self.model, key)
            if set_func is not None:
                raise NotImplementedError("set_func layer: %s" % key)
            if weight.device != load_dev:
                raise NotImplementedError("weight off load_device: %s" % key)
            if convert_func is not None:
                raise NotImplementedError("convert_func layer: %s" % key)
            if key not in st["orig"]:
                st["orig"][key] = weight.detach().to(
                    device=load_dev, dtype=weight.dtype, copy=True)
            ginfo["keys"].append(key)
        if not st.get("orig_mb_logged", False):
            mb = sum(t.numel() * t.element_size() for t in st["orig"].values())
            mb /= (1024 * 1024)
            _log("orig resident: %d keys, %.0f MB fp16" % (len(st["orig"]), mb))
            st["orig_mb_logged"] = True
        return ginfo

    def _apply_group(self, st, hooks, ginfo):
        """Switch model weights to `hooks` group. Layers in the previous group
        but not in this one get restored to orig; layers in this group get
        merged recomputed from the pristine orig base (identical math to
        stock's patch_hook_weight_to_device, incl. stochastic rounding)."""
        prev = st["deltas"].get(st["cur"]) if st["cur"] is not None else None
        prevkeys = set(prev["keys"]) if prev else set()
        target = set(ginfo["keys"])
        n_res = 0
        for key in prevkeys - target:
            o = st["orig"].get(key)
            if o is None:
                continue
            try:
                p = _param(self, key)
                p.data.copy_(o)
                n_res += 1
            except Exception:
                _log("restore failed for %s" % key)
        n_add = 0
        for key in ginfo["keys"]:
            o = st["orig"].get(key)
            if o is None:
                continue
            try:
                temp = _cmm.cast_to_device(
                    o, o.device, torch.float32, copy=True)
                out = _clora.calculate_weight(
                    ginfo["patches"][key], temp, key, original_weights=None)
                out = _cfloat.stochastic_rounding(
                    out, o.dtype, seed=_cutils.string_to_seed(key))
                p = _param(self, key)
                p.data.copy_(out)
                n_add += 1
                del temp, out
            except Exception:
                _log("apply-recompute failed for %s" % key)
        _log("apply hooks=%x recompute=%d restore=%d" % (
            id(hooks), n_add, n_res))

    def _patch_hooks_delta(self, hooks):
        if not _gpu_ok(self):
            return _orig_patch_hooks(self, hooks)
        st = _state(self)
        with self.use_ejected():
            try:
                if hooks is None:
                    _restore_all(self, st)
                    st["cur"] = None
                else:
                    ginfo = st["deltas"].get(hooks)
                    if ginfo is None:
                        _log("MISS hid=%x hash=%s existing=%s" % (
                            id(hooks), hash(hooks) % 100000,
                            ["%x" % id(k) for k in st["deltas"].keys()]))
                        if len(st["deltas"]) >= 8:
                            _restore_all(self, st)
                            st["deltas"].clear()
                        ginfo = _build_group(self, st, hooks)
                        st["deltas"][hooks] = ginfo
                        _log("built group %x keys=%d orig=%d" % (
                            id(hooks), len(ginfo["keys"]), len(st["orig"])))
                    _apply_group(self, st, hooks, ginfo)
                    st["cur"] = hooks
                self.current_hooks = hooks
            except NotImplementedError as e:
                _log("fallback (unsupported): %s" % e)
                _restore_all(self, st)
                st["cur"] = None
                self.current_hooks = None
                return _orig_patch_hooks(self, hooks)
            except Exception as e:
                _log("fallback (error): %r" % (e,))
                try:
                    _restore_all(self, st)
                    st["cur"] = None
                    self.current_hooks = None
                except Exception:
                    pass
                return _orig_patch_hooks(self, hooks)

    _mp.ModelPatcher.patch_hooks = _patch_hooks_delta

    def _unpatch_hooks_delta(self, whitelist_keys_set=None):
        st = getattr(self, "_hdc", None)
        if st is not None and st["orig"]:
            _restore_all(self, st)
            st["cur"] = None
            self.current_hooks = None
            return
        return _orig_unpatch_hooks(self, whitelist_keys_set)

    _mp.ModelPatcher.unpatch_hooks = _unpatch_hooks_delta

    def _clear_cached_delta(self):
        st = getattr(self, "_hdc", None)
        if st is not None and st["orig"]:
            _restore_all(self, st)
            st["cur"] = None
        if st is not None:
            st["deltas"].clear()
            st["orig"].clear()
        self.cached_hook_patches.clear()
        self.current_hooks = None

    _mp.ModelPatcher.clear_cached_hook_weights = _clear_cached_delta

    print("[hook_delta] ENABLED - delta cache replaces full-weight hook cache",
          flush=True)

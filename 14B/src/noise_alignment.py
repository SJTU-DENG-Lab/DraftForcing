"""Per-output-chunk RNG replay with hashes of the tensors actually consumed."""
import hashlib
import os

VERSION = 'chunk_rng_replay_v1'
_state = None
_current = None

def digest(tensor):
    import torch
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def chunk_seed(seed, start):
    key = f'{VERSION}:{int(seed)}:{int(start)}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63-1)

def active():
    return _state is not None


def start_video(seed, initial):
    global _state, _current
    # Hashing every consumed noise synchronizes the device. Seeds are reset either way.
    audit = os.environ.get('NOISE_AUDIT', '0') == '1'
    _state = dict(version=VERSION, video_seed=int(seed), audit_enabled=audit, initial_sha256=digest(initial) if audit else None, calls=[])
    _current = None

def begin(start, role, initial):
    import torch
    global _current
    if _state is None:
        raise RuntimeError('Noise alignment was not initialized')
    if int(start) < 0 or role not in ('draft', 'target'):
        raise ValueError('Chunk noise needs a non-negative start and role draft or target')
    seed = chunk_seed(_state['video_seed'], start)
    torch.manual_seed(seed)
    if initial.device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    if not _state['audit_enabled']:
        _current = None
        return
    _current = dict(start_frame=int(start), role=role, seed=seed,
                    initial_sha256=digest(initial), transitions=[])
    _state['calls'].append(_current)

def draw(flat, pipeline, index, next_timestep):
    import torch
    if _state is not None and not _state['audit_enabled']:
        return torch.randn_like(flat)
    if _current is None or len(_current['transitions']) != index:
        raise RuntimeError('Unexpected denoising noise call order')
    noise = torch.randn_like(flat)
    scheduler = pipeline.scheduler
    requested = torch.as_tensor(next_timestep, device=scheduler.timesteps.device).long()
    nearest = (scheduler.timesteps - requested).abs().argmin()
    _current['transitions'].append(dict(slot=index+1, sha256=digest(noise),
        requested_timestep=int(requested.item()), sigma=float(scheduler.sigmas[nearest].item())))
    _current['schedule'] = [float(x) for x in pipeline.denoising_step_list]
    return noise

def report():
    return _state

def install_on(chunk_runner_cls):
    """Reset RNG at every ChunkRunner chunk, including target, draft and fallback."""
    import sys
    from contextlib import nullcontext

    module = sys.modules[chunk_runner_cls.__module__]
    limit = module.NUM_FRAME_PER_BLOCK

    def generate_chunk(self, noise_chunk, start_frame, capture_hidden=False):
        num_frames = int(noise_chunk.shape[1])
        if not 1 <= num_frames <= limit:
            raise ValueError(f"{self.name}: expected 1..{limit} frames, got {num_frames}")
        if active():
            role = "draft" if "draft" in str(self.name) else "target"
            begin(int(start_frame), role, noise_chunk)
        noisy_input = noise_chunk
        denoised_pred = None
        for index, current_timestep in enumerate(self.pipeline.denoising_step_list):
            timestep = self.torch.ones(
                [1, num_frames], device=self.device, dtype=self.torch.int64
            ) * current_timestep
            should_capture = capture_hidden and index == len(self.pipeline.denoising_step_list) - 1
            if should_capture and self.hidden_capture is None:
                raise RuntimeError(f"{self.name}: capture requested but no hidden capture is enabled")
            with self.hidden_capture.record() if should_capture else nullcontext():
                _, denoised_pred = self.forward(noisy_input, timestep, start_frame)
            if index < len(self.pipeline.denoising_step_list) - 1:
                next_timestep = self.pipeline.denoising_step_list[index + 1]
                flat = denoised_pred.flatten(0, 1)
                step_noise = draw(flat, self.pipeline, index, next_timestep) if active() else self.torch.randn_like(flat)
                noisy_input = self.pipeline.scheduler.add_noise(
                    flat,
                    step_noise,
                    next_timestep * self.torch.ones([num_frames], device=self.device, dtype=self.torch.long),
                ).unflatten(0, denoised_pred.shape[:2])
        if denoised_pred is None:
            raise RuntimeError(f"{self.name}: empty denoising schedule")
        if capture_hidden:
            assert self.hidden_capture is not None
            return denoised_pred, self.hidden_capture.pop()
        return denoised_pred

    chunk_runner_cls.generate_chunk = generate_chunk


def validate_noise(reference, candidate):
    """Validate every actually consumed candidate slot against pure Target."""
    if not reference.get('audit_enabled', True) or not candidate.get('audit_enabled', True):
        raise ValueError('Actual noise audit required')
    if reference['version'] != VERSION or candidate['version'] != VERSION:
        raise ValueError('Noise protocol differs')
    for key in ('video_seed', 'initial_sha256'):
        if reference[key] != candidate[key]:
            raise ValueError(f'Noise mismatch: {key}')
    refs = {c['start_frame']: c for c in reference['calls']}
    if len(reference['calls']) != 7 or set(refs) != set(range(0,21,3)):
        raise ValueError('Reference must contain seven Target chunks')
    if any(c['role'] != 'target' or len(c['transitions']) != 4 for c in refs.values()):
        raise ValueError('Unexpected reference schedule')
    if {c['start_frame'] for c in candidate['calls']} != set(refs):
        raise ValueError('Missing candidate chunk noise')
    for call in candidate['calls']:
        ref = refs[call['start_frame']]
        for key in ('seed','initial_sha256'):
            if call[key] != ref[key]: raise ValueError(f'Chunk noise mismatch: {key}')
        expected = 3 if call['role']=='draft' else 4
        if len(call['transitions']) != expected: raise ValueError('Wrong number of noise transitions')
        for a,b in zip(call['transitions'],ref['transitions']):
            if (a['slot'],a['sha256']) != (b['slot'],b['sha256']):
                raise ValueError(f'Re-noise mismatch at chunk {call["start_frame"]}, slot {a["slot"]}')

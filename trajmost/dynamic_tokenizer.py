"""Motion boundary supervision and variable-length partitioning."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional


class DynamicTokenizer(nn.Module):
    """
    Adaptive motion-state tokenizer.

    Segment trajectories using changes in speed, acceleration and heading.
    Rapid changes favor short spans that preserve local detail.
    Steady motion favors longer spans.
    """

    def __init__(
        self,
        mode: str = 'dynamic_multiscale_changepoint',
        token_lengths: List[int] = (1, 2, 4, 8),  # Multiscale comparison windows
        min_segment_len: Optional[int] = None,
        max_segment_len: Optional[int] = None,
        fixed_token_length: Optional[int] = None,
        device: str = 'cuda',
        use_change_score: bool = True,
        use_length_smoothing: bool = True,
        tail_fine_k: int = 0,
        tail_fine_length: int = 1,
        anchor_peak_compression_weight: float = 0.45,
        anchor_peak_length_penalty: float = 0.04,
        anchor_peak_short_bias: float = 0.0,
        anchor_peak_strong_bonus: float = 0.35,
        anchor_peak_strong_min_len: int = 2,
    ):
        super().__init__()

        if mode != 'dynamic_multiscale_changepoint':
            raise ValueError("Only multiscale changepoint segmentation is supported.")

        self.mode = mode
        self.token_lengths = token_lengths
        self.min_segment_len = max(1, int(min_segment_len)) if min_segment_len is not None else max(1, min(token_lengths))
        self.max_segment_len = max(self.min_segment_len, int(max_segment_len)) if max_segment_len is not None else max(token_lengths)
        self.fixed_token_length = fixed_token_length
        self.device = device
        self.use_change_score = use_change_score
        self.use_length_smoothing = use_length_smoothing
        self.tail_fine_k = max(0, int(tail_fine_k))
        self.tail_fine_length = max(1, int(tail_fine_length))
        self.anchor_peak_compression_weight = float(anchor_peak_compression_weight)
        self.anchor_peak_length_penalty = float(anchor_peak_length_penalty)
        self.anchor_peak_short_bias = float(anchor_peak_short_bias)
        self.anchor_peak_strong_bonus = float(anchor_peak_strong_bonus)
        self.anchor_peak_strong_min_len = max(1, int(anchor_peak_strong_min_len))

        # Keep the original selector parameters for checkpoint compatibility.
        self.length_selector = nn.Sequential(
            nn.Linear(6, 32),  # Summary features for speed, acceleration and heading
            nn.ReLU(),
            nn.Linear(32, len(token_lengths)),
            nn.Softmax(dim=-1)
        )

        # Learned boundary scorer
        self.boundary_proj = nn.Sequential(
            nn.Linear(14, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.boundary_scorer = nn.Sequential(
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        trajectory: torch.Tensor,
        boundary_context: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Partition each trajectory into contiguous primitives.

        Args:
            trajectory: [batch_size, seq_len, feature_dim]

        Returns:
            {
                'tokens': Padded primitive tensors.
                'token_lengths': Number of points per primitive.
                'token_indices': Half-open spans in the input trajectory.
            }
        """
        tokens, token_info = self._partition(trajectory, boundary_context)
        output = {
            'tokens': tokens,
            'token_lengths': token_info['lengths'],
            'token_lengths_tensor': token_info['lengths_tensor'],
            'token_indices': token_info['indices'],
        }
        if 'boundary_loss' in token_info:
            output['boundary_loss'] = token_info['boundary_loss']
        return output

    def _vectorized_boundary_features(
        self,
        traj: torch.Tensor,
        boundary_context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build pairwise boundary features for all adjacent point pairs."""
        seq_len, feature_dim = traj.shape
        if seq_len <= 1:
            empty = torch.zeros(0, 14, device=traj.device, dtype=traj.dtype)
            return empty, torch.zeros(0, device=traj.device, dtype=traj.dtype)

        prev = traj[:-1]
        curr = traj[1:]
        n = seq_len - 1

        speed_prev = prev[:, 8] if feature_dim > 8 else torch.zeros(n, device=traj.device, dtype=traj.dtype)
        speed_curr = curr[:, 8] if feature_dim > 8 else torch.zeros_like(speed_prev)
        accel_prev = prev[:, 9] if feature_dim > 9 else torch.zeros_like(speed_prev)
        accel_curr = curr[:, 9] if feature_dim > 9 else torch.zeros_like(speed_prev)
        heading_prev = prev[:, 10] if feature_dim > 10 else torch.zeros_like(speed_prev)
        heading_curr = curr[:, 10] if feature_dim > 10 else torch.zeros_like(speed_prev)

        speed_scale = traj[:, 8].abs().mean() + 1e-3 if feature_dim > 8 else torch.tensor(1.0, device=traj.device, dtype=traj.dtype)
        accel_scale = traj[:, 9].abs().mean() + 1e-3 if feature_dim > 9 else torch.tensor(1.0, device=traj.device, dtype=traj.dtype)
        speed_change = (speed_curr - speed_prev).abs() / speed_scale
        accel_change = (accel_curr - accel_prev).abs() / accel_scale
        heading_delta = torch.remainder((heading_curr - heading_prev).abs(), 360.0)
        heading_change = torch.minimum(heading_delta, 360.0 - heading_delta) / 60.0

        delta_t = (curr[:, 7] - prev[:, 7]).abs() / 60.0 if feature_dim > 7 else torch.zeros_like(speed_change)
        delta_lng = (curr[:, 3] - prev[:, 3]).abs() if feature_dim > 3 else torch.zeros_like(speed_change)
        delta_lat = (curr[:, 4] - prev[:, 4]).abs() if feature_dim > 4 else torch.zeros_like(speed_change)
        step_dist = torch.sqrt(delta_lng * delta_lng + delta_lat * delta_lat + 1e-6)
        rel_pos = torch.arange(1, seq_len, device=traj.device, dtype=traj.dtype) / max(seq_len - 1, 1)
        local_speed = (speed_prev + speed_curr) * 0.5
        local_accel = (accel_prev + accel_curr) * 0.5

        if boundary_context is None:
            context = torch.zeros(n, 4, device=traj.device, dtype=traj.dtype)
        else:
            boundary_context = boundary_context.to(device=traj.device, dtype=traj.dtype)
            if boundary_context.dim() == 1:
                context = boundary_context.view(1, 4).expand(n, 4)
            else:
                context = boundary_context[:n].reshape(n, 4)

        features = torch.stack([
            speed_change,
            accel_change,
            heading_change,
            delta_t,
            rel_pos,
            step_dist,
            delta_lng,
            delta_lat,
            local_speed,
            local_accel,
        ], dim=-1)
        features = torch.cat([features, context], dim=-1)

        road_switch = (curr[:, 1] != prev[:, 1]).to(traj.dtype) if feature_dim > 1 else torch.zeros_like(speed_change)
        change_strength = speed_change + 0.7 * accel_change + 0.5 * heading_change + 0.3 * road_switch
        heuristic_target = (change_strength.detach() > 1.8).to(traj.dtype)
        return features, heuristic_target

    def _boundary_strength_components(
        self,
        pair_features: torch.Tensor,
        boundary_prob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return boundary strength, motion prior, and semantic signal."""
        if pair_features.numel() == 0:
            empty = torch.zeros(0, device=boundary_prob.device, dtype=boundary_prob.dtype)
            return empty, empty, empty

        semantic_boundary = torch.zeros_like(boundary_prob)
        if pair_features.shape[-1] >= 14:
            semantic_context = pair_features[:, 10:14]
            semantic_boundary = torch.sigmoid(
                0.70 * semantic_context[:, 0]
                + 0.45 * semantic_context[:, 1].abs()
                + 0.35 * semantic_context[:, 2]
                + 0.25 * semantic_context[:, 3].abs()
            )
        semantic_signal = torch.clamp((semantic_boundary - 0.50) * 2.0, min=0.0, max=1.0)
        motion_prior = torch.sigmoid(
            1.20 * pair_features[:, 0]
            + 0.85 * pair_features[:, 1]
            + 0.70 * pair_features[:, 2]
            + 0.12 * pair_features[:, 3]
            + 0.30 * semantic_boundary
            - 1.15
        )
        motion_signal = torch.clamp((motion_prior - 0.30) * 1.70, min=0.0, max=1.0)
        learned_signal = torch.clamp((boundary_prob - 0.55) * 2.25, min=0.0, max=1.0)
        endpoint_focus = torch.sigmoid(8.0 * (pair_features[:, 4] - 0.68))
        step_salience = torch.sigmoid(2.0 * pair_features[:, 5] - 0.75)
        event_signal = torch.maximum(torch.maximum(semantic_signal, motion_signal), learned_signal)
        boundary_strength = (
            0.42 * semantic_signal
            + 0.30 * motion_signal
            + 0.18 * learned_signal
            + 0.06 * step_salience * event_signal
            + 0.04 * endpoint_focus * event_signal
        ).clamp(0.0, 1.0)
        return boundary_strength, motion_prior, semantic_signal

    def _multiscale_changepoint_boundaries(
        self,
        traj: torch.Tensor,
        pair_features: torch.Tensor,
        boundary_prob: torch.Tensor,
        body_len: int,
    ) -> List[Tuple[int, int]]:
        """Segment by multi-scale motion change-points.

        The previous semantic-event mode assigned each adjacent transition to a
        hand-crafted event class.  This variant instead asks whether the motion
        statistics on the left and right side of a candidate boundary disagree
        consistently across several temporal scales.  Smooth spans are merged,
        while boundaries with stable multi-scale contrast stay fine-grained.
        """
        body_len = min(int(body_len), int(traj.shape[0]))
        if body_len <= 0:
            return []
        if body_len == 1:
            return [(0, 1)]

        min_len = max(1, self.min_segment_len)
        max_len = max(min_len, self.max_segment_len)
        pair_count = body_len - 1

        boundary_strength, motion_prior, semantic_signal = self._boundary_strength_components(
            pair_features[:pair_count],
            boundary_prob[:pair_count],
        )
        if boundary_strength.numel() == 0:
            return [(i, min(i + max_len, body_len)) for i in range(0, body_len, max_len)]

        pf = pair_features[:pair_count].detach().float().cpu().numpy()
        points = traj[:body_len].detach().float().cpu().numpy()
        learned_boundary = boundary_prob[:pair_count].detach().float().cpu().numpy()
        boundary_np = boundary_strength.detach().float().cpu().numpy()
        motion_np = motion_prior.detach().float().cpu().numpy()
        semantic_np = semantic_signal.detach().float().cpu().numpy()

        feature_dim = points.shape[1]
        coord = points[:, 3:5] if feature_dim > 4 else np.zeros((body_len, 2), dtype=np.float32)
        speed = points[:, 8] if feature_dim > 8 else np.zeros(body_len, dtype=np.float32)
        accel = points[:, 9] if feature_dim > 9 else np.zeros(body_len, dtype=np.float32)
        heading = points[:, 10] if feature_dim > 10 else np.zeros(body_len, dtype=np.float32)
        road = points[:, 1] if feature_dim > 1 else np.zeros(body_len, dtype=np.float32)

        speed_scale = float(np.mean(np.abs(speed)) + np.std(speed) + 1e-3)
        accel_scale = float(np.mean(np.abs(accel)) + np.std(accel) + 1e-3)
        heading_scale = float(np.std(heading) + np.mean(np.abs(heading)) + 1e-3)

        speed_change = np.abs(pf[:, 0])
        accel_change = np.abs(pf[:, 1])
        heading_change = np.abs(pf[:, 2])
        time_gap = np.abs(pf[:, 3])
        rel_pos = np.clip(pf[:, 4], 0.0, 1.0)
        step_dist = np.abs(pf[:, 5])
        road_switch = (road[1:] != road[:-1]).astype(np.float32)

        local_motion = (
            0.32 * speed_change
            + 0.24 * accel_change
            + 0.24 * heading_change
            + 0.08 * time_gap
            + 0.12 * step_dist
        )

        scales = [s for s in (1, 2, 4, 8) if s <= max(max_len, 1)]
        if not scales:
            scales = [1]
        multiscale = np.zeros(pair_count, dtype=np.float32)
        support = np.zeros(pair_count, dtype=np.float32)

        def direction(slice_coord: np.ndarray) -> np.ndarray:
            if slice_coord.shape[0] <= 1:
                return np.zeros(2, dtype=np.float32)
            return slice_coord[-1] - slice_coord[0]

        for scale in scales:
            scale_weight = 1.0 / np.sqrt(float(scale))
            for cut in range(pair_count):
                left_start = max(0, cut + 1 - scale)
                left_end = cut + 1
                right_start = cut + 1
                right_end = min(body_len, cut + 1 + scale)
                if left_end <= left_start or right_end <= right_start:
                    continue

                left_speed = speed[left_start:left_end]
                right_speed = speed[right_start:right_end]
                left_accel = accel[left_start:left_end]
                right_accel = accel[right_start:right_end]
                left_heading = heading[left_start:left_end]
                right_heading = heading[right_start:right_end]
                left_coord = coord[left_start:left_end]
                right_coord = coord[right_start:right_end]

                speed_gap = abs(float(np.mean(left_speed) - np.mean(right_speed))) / speed_scale
                accel_gap = abs(float(np.mean(left_accel) - np.mean(right_accel))) / accel_scale
                heading_gap = abs(float(np.mean(left_heading) - np.mean(right_heading))) / heading_scale

                left_dir = direction(left_coord)
                right_dir = direction(right_coord)
                left_norm = float(np.linalg.norm(left_dir))
                right_norm = float(np.linalg.norm(right_dir))
                if left_norm > 1e-6 and right_norm > 1e-6:
                    cosine = float(np.dot(left_dir, right_dir) / (left_norm * right_norm + 1e-6))
                    direction_gap = 0.5 * (1.0 - np.clip(cosine, -1.0, 1.0))
                else:
                    direction_gap = 0.0

                if left_coord.shape[0] > 1:
                    left_step = np.linalg.norm(np.diff(left_coord, axis=0), axis=1).mean()
                else:
                    left_step = 0.0
                if right_coord.shape[0] > 1:
                    right_step = np.linalg.norm(np.diff(right_coord, axis=0), axis=1).mean()
                else:
                    right_step = 0.0
                step_gap = abs(float(left_step - right_step)) / (abs(float(left_step)) + abs(float(right_step)) + 1e-6)

                contrast = (
                    0.30 * speed_gap
                    + 0.20 * accel_gap
                    + 0.20 * heading_gap
                    + 0.20 * direction_gap
                    + 0.10 * step_gap
                )
                multiscale[cut] += scale_weight * contrast
                support[cut] += scale_weight

        multiscale = multiscale / np.maximum(support, 1e-6)
        multiscale_center = float(np.median(multiscale))
        multiscale_spread = float(np.std(multiscale) + 0.05)
        multiscale_signal = np.clip((multiscale - multiscale_center) / multiscale_spread, 0.0, 1.5)

        raw_boundary = (
            0.34 * multiscale_signal
            + 0.20 * local_motion
            + 0.18 * boundary_np
            + 0.12 * motion_np
            + 0.08 * semantic_np
            + 0.06 * road_switch
            + 0.02 * np.clip((rel_pos - 0.72) / 0.28, 0.0, 1.0)
        )
        raw_center = float(np.median(raw_boundary))
        raw_spread = float(np.std(raw_boundary) + 0.06)
        change_score = np.clip(0.50 + 0.50 * (raw_boundary - raw_center) / raw_spread, 0.0, 1.4)

        peak_bonus = np.zeros(pair_count, dtype=np.float32)
        if pair_count > 2:
            peak_bonus[1:-1] = (
                (change_score[1:-1] >= change_score[:-2])
                & (change_score[1:-1] >= change_score[2:])
            ).astype(np.float32)

        variation = np.clip(local_motion + 0.45 * multiscale_signal + 0.25 * road_switch, 0.0, 2.5)

        def prefix(values: np.ndarray) -> np.ndarray:
            out = np.zeros(body_len, dtype=np.float32)
            out[1:] = np.cumsum(values[:pair_count], dtype=np.float32)
            return out

        p_change = prefix(change_score)
        p_var = prefix(variation)
        p_peak = prefix(peak_bonus)
        p_learned = prefix(np.clip(learned_boundary, 0.0, 1.0))

        dp_scores = [float("-inf")] * (body_len + 1)
        dp_prev = [-1] * (body_len + 1)
        dp_scores[0] = 0.0

        for end in range(1, body_len + 1):
            lower = max(0, end - max_len)
            upper = end - min_len
            if upper < lower and end < body_len:
                continue
            upper = max(lower, upper)
            for start in range(lower, upper + 1):
                seg_len = end - start
                if seg_len <= 0:
                    continue
                if start > 0 and dp_prev[start] < 0:
                    continue

                internal_pairs = max(seg_len - 1, 1)
                if end - 1 > start:
                    internal_change = float((p_change[end - 1] - p_change[start]) / internal_pairs)
                    internal_variation = float((p_var[end - 1] - p_var[start]) / internal_pairs)
                    internal_peaks = float((p_peak[end - 1] - p_peak[start]) / internal_pairs)
                    learned_internal = float((p_learned[end - 1] - p_learned[start]) / internal_pairs)
                else:
                    internal_change = 0.0
                    internal_variation = 0.0
                    internal_peaks = 0.0
                    learned_internal = 0.0

                if end < body_len:
                    cut_idx = end - 1
                    cut_score = float(change_score[cut_idx])
                    cut_peak = float(peak_bonus[cut_idx])
                    cut_learned = float(learned_boundary[cut_idx])
                    cut_road = float(road_switch[cut_idx])
                else:
                    cut_score = 0.0
                    cut_peak = 0.0
                    cut_learned = 0.0
                    cut_road = 0.0

                rel_end = end / max(body_len, 1)
                endpoint_focus = max(0.0, (rel_end - 0.70) / 0.30)
                coherence = float(np.exp(-1.10 * internal_variation)) * max(0.0, 1.0 - 0.35 * internal_peaks)
                target_len = 1.0 + (max_len - 1.0) * coherence * max(0.0, 1.0 - min(internal_change, 1.0))
                target_len = max(float(min_len), min(float(max_len), target_len))
                length_penalty = abs(seg_len - target_len) / max(target_len, 1.0)
                length_reward = np.log1p(seg_len) / np.log1p(max_len)

                cut_reward = cut_score + 0.18 * cut_peak + 0.12 * cut_learned + 0.15 * cut_road
                compression_reward = length_reward * coherence * max(0.0, 1.0 - 0.55 * internal_change)
                fine_detail_reward = max(0.0, min(internal_change, 1.0) - 0.35) * (
                    (max_len - seg_len) / max(max_len - min_len, 1)
                )
                short_smooth_penalty = 0.0
                if seg_len == 1 and cut_reward < 0.70 and internal_change < 0.35 and endpoint_focus < 0.35:
                    short_smooth_penalty = 0.55

                transition_score = (
                    1.06 * cut_reward
                    + 0.48 * compression_reward
                    + 0.18 * fine_detail_reward
                    + 0.10 * endpoint_focus * max(0.0, (max_len - seg_len) / max(max_len - min_len, 1))
                    - 0.44 * length_penalty
                    - 0.50 * internal_change
                    - 0.38 * internal_variation
                    - 0.16 * learned_internal
                    - 0.20
                    - short_smooth_penalty
                )
                candidate = dp_scores[start] + transition_score
                if candidate > dp_scores[end]:
                    dp_scores[end] = candidate
                    dp_prev[end] = start

        if dp_prev[body_len] < 0:
            return [(i, min(i + max_len, body_len)) for i in range(0, body_len, max_len)]

        segments = []
        cur = body_len
        while cur > 0:
            prev = dp_prev[cur]
            if prev < 0:
                break
            segments.append((prev, cur))
            cur = prev
        segments.reverse()
        return segments

    def _partition(
        self,
        trajectory: torch.Tensor,
        boundary_context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict]:
        """Score adjacent point pairs, optimize the prefix and append the tail."""
        batch_size, seq_len, feature_dim = trajectory.shape
        max_len = self.max_segment_len

        all_tokens = []
        all_lengths = []
        all_indices = []
        boundary_losses = []

        for b in range(batch_size):
            traj = trajectory[b]
            context_b = None if boundary_context is None else boundary_context[b]
            pair_features, targets = self._vectorized_boundary_features(traj, context_b)
            if pair_features.numel() > 0:
                boundary_prob = self.boundary_scorer(self.boundary_proj(pair_features)).squeeze(-1)
                boundary_losses.append(nn.functional.binary_cross_entropy(boundary_prob, targets))
            else:
                boundary_prob = torch.zeros(0, device=trajectory.device, dtype=trajectory.dtype)

            tokens = []
            lengths = []
            indices = []
            body_len = max(0, seq_len - self.tail_fine_k)
            body_segments = self._multiscale_changepoint_boundaries(
                traj, pair_features, boundary_prob, body_len
            )
            for start, end in body_segments:
                if end <= start:
                    continue
                token = traj[start:end]
                tokens.append(token)
                lengths.append(end - start)
                indices.append((start, end))
            start = body_len
            while start < seq_len:
                end = min(start + self.tail_fine_length, seq_len)
                token = traj[start:end]
                tokens.append(token)
                lengths.append(end - start)
                indices.append((start, end))
                start = end

            all_tokens.append(tokens)
            all_lengths.append(lengths)
            all_indices.append(indices)

        max_num_tokens = max(len(t) for t in all_tokens)
        max_token_len = max(
            max_len,
            max(
                (token.shape[0] for tokens in all_tokens for token in tokens),
                default=max_len,
            ),
        )
        batch_padded = []
        for b in range(batch_size):
            token_tensors = []
            for token in all_tokens[b]:
                token_len = token.shape[0]
                if token_len < max_token_len:
                    pad = torch.zeros(max_token_len - token_len, feature_dim, device=trajectory.device, dtype=trajectory.dtype)
                    token = torch.cat([token, pad], dim=0)
                token_tensors.append(token)
            while len(token_tensors) < max_num_tokens:
                token_tensors.append(torch.zeros(max_token_len, feature_dim, device=trajectory.device, dtype=trajectory.dtype))
            batch_padded.append(torch.stack(token_tensors, dim=0))

        padded_tokens = torch.stack(batch_padded, dim=0)
        lengths_tensor = torch.zeros(batch_size, max_num_tokens, device=trajectory.device, dtype=torch.long)
        for b, lengths in enumerate(all_lengths):
            if lengths:
                lengths_tensor[b, :len(lengths)] = torch.tensor(lengths, device=trajectory.device, dtype=torch.long)
        token_info = {'lengths': all_lengths, 'indices': all_indices, 'lengths_tensor': lengths_tensor}
        if boundary_losses:
            token_info['boundary_loss'] = torch.stack(boundary_losses).mean()
        return padded_tokens, token_info

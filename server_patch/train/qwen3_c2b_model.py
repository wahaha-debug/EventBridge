"""Lightweight explicit core-to-boundary contrast model."""

import math

import torch
from torch import nn
from torch.nn import functional as F


ACTION_NAMES = ("expand", "keep", "shrink")
DELTA_MULTIPLIERS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
SCALE_MULTIPLIERS = (0.5, 1.0, 2.0)


def boundary_geometry(timestamps, valid_mask, start, end):
    """Return the GT-free temporal geometry used by the metadata control."""
    valid_times = timestamps.masked_fill(~valid_mask, 0.0)
    duration = valid_times.max(dim=1).values.clamp_min(1e-3)
    length = (end - start).clamp_min(0.0)
    step = (0.15 * length).clamp(1.0, 4.0)
    return torch.stack(
        [
            start / duration,
            end / duration,
            length / duration,
            step / duration,
            start / length.clamp_min(1e-3),
            (duration - end) / length.clamp_min(1e-3),
            (start > 0).to(start.dtype),
            (end < duration).to(start.dtype),
        ],
        dim=-1,
    )


def move_to_action(side, move):
    if move == "keep":
        return 1
    if side == "left":
        return 0 if move == "earlier" else 2
    return 2 if move == "earlier" else 0


def apply_actions(span, left_action, right_action, duration):
    start, end = map(float, span)
    step = min(max(0.15 * (end - start), 1.0), 4.0)
    if left_action == 0:
        start -= step
    elif left_action == 2:
        start += step
    if right_action == 0:
        end += step
    elif right_action == 2:
        end -= step
    start = min(max(start, 0.0), float(duration))
    end = min(max(end, 0.0), float(duration))
    if end <= start + 0.1:
        return list(map(float, span))
    return [start, end]


def action_space_spec(action_space):
    if action_space in ("direction3", "factorized"):
        return 3, 1
    if action_space == "delta7":
        return len(DELTA_MULTIPLIERS), DELTA_MULTIPLIERS.index(0.0)
    raise ValueError(f"unknown action space: {action_space}")


def apply_factorized_actions(
    span,
    left_action,
    right_action,
    duration,
    left_scale=1,
    right_scale=1,
):
    start, end = map(float, span)
    step = min(max(0.15 * (end - start), 1.0), 4.0)
    if left_action != 1:
        direction = -1.0 if left_action == 0 else 1.0
        start += direction * SCALE_MULTIPLIERS[left_scale] * step
    if right_action != 1:
        direction = 1.0 if right_action == 0 else -1.0
        end += direction * SCALE_MULTIPLIERS[right_scale] * step
    start = min(max(start, 0.0), float(duration))
    end = min(max(end, 0.0), float(duration))
    if end <= start + 0.1:
        return list(map(float, span))
    return [start, end]


def apply_boundary_actions(
    span,
    left_action,
    right_action,
    duration,
    action_space="direction3",
    left_scale=1,
    right_scale=1,
):
    if action_space == "direction3":
        return apply_actions(span, left_action, right_action, duration)
    if action_space == "factorized":
        return apply_factorized_actions(
            span,
            left_action,
            right_action,
            duration,
            left_scale,
            right_scale,
        )
    if action_space != "delta7":
        raise ValueError(f"unknown action space: {action_space}")
    start, end = map(float, span)
    step = min(max(0.15 * (end - start), 1.0), 4.0)
    start += DELTA_MULTIPLIERS[left_action] * step
    end += DELTA_MULTIPLIERS[right_action] * step
    start = min(max(start, 0.0), float(duration))
    end = min(max(end, 0.0), float(duration))
    if end <= start + 0.1:
        return list(map(float, span))
    return [start, end]


class Core2Boundary(nn.Module):
    def __init__(
        self,
        input_dim=4096,
        hidden_dim=512,
        dropout=0.1,
        num_actions=3,
        factorized=False,
        core_pooling="attention",
        use_outside=True,
        shared_heads=False,
        refineability=False,
        causal_refineability=False,
        causal_refineability_version=1,
        causal_action_only=False,
        use_geometry=False,
    ):
        super().__init__()
        if core_pooling not in ("attention", "mean", "none"):
            raise ValueError(f"unknown core pooling: {core_pooling}")
        self.core_pooling = core_pooling
        self.use_outside = use_outside
        self.shared_heads = shared_heads
        self.refineability = refineability
        self.causal_refineability = causal_refineability
        self.causal_refineability_version = causal_refineability_version
        self.causal_action_only = causal_action_only
        self.use_geometry = use_geometry
        self.intervention = "none"
        self.visual_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.query_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        feature_dim = hidden_dim * 7 + 2 + (8 if use_geometry else 0)
        causal_feature_dim = hidden_dim * 3 + 7
        action_feature_dim = (
            causal_feature_dim if causal_action_only else feature_dim
        )
        self.left_head = self._head(
            action_feature_dim, hidden_dim, dropout, num_actions
        )
        self.right_head = (
            self.left_head
            if shared_heads
            else self._head(action_feature_dim, hidden_dim, dropout, num_actions)
        )
        if refineability:
            refine_feature_dim = (
                hidden_dim * 3
                + (7 if causal_refineability_version >= 2 else 2)
                if causal_refineability
                else feature_dim
            )
            self.left_refine_head = self._head(
                refine_feature_dim, hidden_dim, dropout, 1
            )
            self.right_refine_head = (
                self.left_refine_head
                if shared_heads
                else self._head(refine_feature_dim, hidden_dim, dropout, 1)
            )
        self.factorized = factorized
        if factorized:
            self.left_scale_head = self._head(
                action_feature_dim, hidden_dim, dropout, len(SCALE_MULTIPLIERS)
            )
            self.right_scale_head = (
                self.left_scale_head
                if shared_heads
                else self._head(
                    action_feature_dim,
                    hidden_dim,
                    dropout,
                    len(SCALE_MULTIPLIERS),
                )
            )

    @staticmethod
    def _head(input_dim, hidden_dim, dropout, num_actions):
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    @staticmethod
    def _masked_attention_pool(tokens, mask, anchor):
        scores = (tokens * anchor[:, None]).sum(-1) / math.sqrt(tokens.shape[-1])
        valid = mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[~valid, 0] = True
        scores = scores.masked_fill(~safe_mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=1) * safe_mask
        pooled = (weights[..., None] * tokens).sum(dim=1)
        pooled[~valid] = 0
        return pooled, valid.to(tokens.dtype).unsqueeze(-1)

    @staticmethod
    def _masked_mean_pool(tokens, mask):
        valid = mask.any(dim=1)
        weights = mask.to(tokens.dtype)
        pooled = (tokens * weights[..., None]).sum(dim=1)
        pooled = pooled / weights.sum(dim=1, keepdim=True).clamp_min(1)
        pooled[~valid] = 0
        return pooled, valid.to(tokens.dtype).unsqueeze(-1)

    def _boundary_feature(self, tokens, core, query, inside, outside):
        anchor = core + query
        inside_value, inside_present = self._masked_attention_pool(
            tokens, inside, anchor
        )
        if self.use_outside:
            outside_value, outside_present = self._masked_attention_pool(
                tokens, outside, anchor
            )
        else:
            outside_value = torch.zeros_like(inside_value)
            outside_present = torch.zeros_like(inside_present)
        return torch.cat(
            [
                core,
                query,
                inside_value,
                outside_value,
                inside_value - core,
                outside_value - core,
                inside_value - outside_value,
                inside_present,
                outside_present,
            ],
            dim=-1,
        )

    def boundary_features(self, frame_tokens, timestamps, valid_mask, spans):
        tokens = self.visual_projection(frame_tokens)
        query = self.query_projection(spans["query"])
        start = spans["start"][:, None]
        end = spans["end"][:, None]
        step = (0.15 * (end - start)).clamp(1.0, 4.0)
        times = timestamps
        if self.core_pooling == "none":
            core = torch.zeros_like(query)
        else:
            core_mask = valid_mask & (times >= start) & (times <= end)
            missing_core = ~core_mask.any(dim=1)
            if missing_core.any():
                midpoint = (start + end) / 2
                distance = (times - midpoint).abs().masked_fill(
                    ~valid_mask, torch.inf
                )
                nearest = distance.argmin(dim=1)
                core_mask[missing_core, nearest[missing_core]] = True
            if self.core_pooling == "attention":
                core, _ = self._masked_attention_pool(tokens, core_mask, query)
            else:
                core, _ = self._masked_mean_pool(tokens, core_mask)

        left_inside = valid_mask & (times >= start) & (times < start + step)
        left_outside = valid_mask & (times >= start - step) & (times < start)
        right_inside = valid_mask & (times > end - step) & (times <= end)
        right_outside = valid_mask & (times > end) & (times <= end + step)
        if self.intervention == "inside_outside_swap":
            left_inside, left_outside = left_outside, left_inside
            right_inside, right_outside = right_outside, right_inside
        elif self.intervention not in ("none", "head_bias_only"):
            raise ValueError(f"unknown boundary intervention: {self.intervention}")
        left = self._boundary_feature(
            tokens, core, query, left_inside, left_outside
        )
        right = self._boundary_feature(
            tokens, core, query, right_inside, right_outside
        )
        if self.use_geometry:
            geometry = boundary_geometry(
                timestamps,
                valid_mask,
                start.squeeze(-1),
                end.squeeze(-1),
            ).to(tokens.dtype)
            left = torch.cat([left, geometry], dim=-1)
            right = torch.cat([right, geometry], dim=-1)
        return left, right

    def causal_boundary_features(self, left, right, version=2):
        hidden = self.visual_projection[1].out_features
        # Keep only explicit core-to-boundary contrasts and region presence.
        # Raw core/query/boundary vectors and geometry are deliberately absent.
        def causal_slice(feature):
            contrasts = feature[:, 4 * hidden : 7 * hidden]
            presence = feature[:, 7 * hidden : 7 * hidden + 2]
            if version < 2:
                return torch.cat([contrasts, presence], dim=-1)
            core = feature[:, :hidden]
            query = feature[:, hidden : 2 * hidden]
            inside = feature[:, 2 * hidden : 3 * hidden]
            outside = feature[:, 3 * hidden : 4 * hidden]

            def cosine(left_value, right_value):
                return F.cosine_similarity(
                    left_value.float(), right_value.float(), dim=-1
                ).to(feature.dtype).unsqueeze(-1)

            support = torch.cat(
                [
                    cosine(inside, core),
                    cosine(outside, core),
                    cosine(inside, query),
                    cosine(outside, query),
                    cosine(inside, outside),
                ],
                dim=-1,
            )
            return torch.cat([contrasts, support, presence], dim=-1)

        return causal_slice(left), causal_slice(right)

    def refineability_features(self, left, right):
        if not self.causal_refineability:
            return left, right
        return self.causal_boundary_features(
            left, right, self.causal_refineability_version
        )

    def forward(self, frame_tokens, timestamps, valid_mask, spans):
        left, right = self.boundary_features(
            frame_tokens, timestamps, valid_mask, spans
        )
        if self.intervention == "head_bias_only":
            left = torch.zeros_like(left)
            right = torch.zeros_like(right)
        action_left, action_right = (
            self.causal_boundary_features(left, right)
            if self.causal_action_only
            else (left, right)
        )
        directions = self.left_head(action_left), self.right_head(action_right)
        if self.refineability:
            if self.factorized:
                raise ValueError("refineability head requires direction3")
            refine_left, refine_right = self.refineability_features(left, right)
            return (
                *directions,
                self.left_refine_head(refine_left).squeeze(-1),
                self.right_refine_head(refine_right).squeeze(-1),
            )
        if not self.factorized:
            return directions
        return (
            *directions,
            self.left_scale_head(action_left),
            self.right_scale_head(action_right),
        )


class TokenInteractionCore2Boundary(nn.Module):
    """Geometry-conditioned local token interaction at both boundaries."""

    def __init__(
        self,
        input_dim=4096,
        hidden_dim=512,
        dropout=0.1,
        num_actions=3,
        core_pooling="attention",
        use_outside=True,
        shared_heads=False,
        canonical_boundaries=False,
        shared_transition=False,
        phase_core=False,
        joint_actions=False,
        contrast_only=False,
        ordered_evidence_only=False,
        ordered_vector_evidence=False,
        strict_query_support=False,
        pairwise_candidate_value=False,
    ):
        super().__init__()
        if hidden_dim % 8:
            raise ValueError("hidden_dim must be divisible by 8")
        if core_pooling not in ("attention", "mean", "none"):
            raise ValueError(f"unknown core pooling: {core_pooling}")
        self.core_pooling = core_pooling
        self.use_outside = use_outside
        self.shared_heads = shared_heads
        self.canonical_boundaries = canonical_boundaries
        self.shared_transition = shared_transition
        self.phase_core = phase_core
        self.joint_actions = joint_actions
        self.contrast_only = contrast_only
        self.ordered_evidence_only = ordered_evidence_only
        self.ordered_vector_evidence = ordered_vector_evidence
        self.strict_query_support = strict_query_support
        self.pairwise_candidate_value = pairwise_candidate_value
        self.intervention = "none"
        self.uses_ordered_evidence = (
            ordered_evidence_only or ordered_vector_evidence
        )
        if ordered_evidence_only and ordered_vector_evidence:
            raise ValueError("select only one ordered evidence representation")
        if strict_query_support and not self.uses_ordered_evidence:
            raise ValueError("strict query support requires ordered evidence")
        if pairwise_candidate_value and not joint_actions:
            raise ValueError("pairwise candidate value requires joint actions")
        if pairwise_candidate_value and (
            self.uses_ordered_evidence or contrast_only
        ):
            raise ValueError(
                "pairwise candidate value is a standalone evidence path"
            )
        if self.uses_ordered_evidence and contrast_only:
            raise ValueError(
                "ordered evidence is incompatible with contrast-only"
            )
        self.visual_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.query_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        if pairwise_candidate_value:
            # All actions share this scorer. Candidate identity can only enter
            # through its before/after visual evidence, not an action embedding.
            pair_feature_dim = 64
            self.support_logit_scale = nn.Parameter(
                torch.tensor(math.log(10.0))
            )
            self.candidate_value_head = nn.Sequential(
                nn.LayerNorm(pair_feature_dim),
                nn.Linear(pair_feature_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            return
        if self.uses_ordered_evidence:
            if not strict_query_support:
                self.event_support_head = nn.Sequential(
                    nn.LayerNorm(hidden_dim * 4),
                    nn.Linear(hidden_dim * 4, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
            feature_dim = hidden_dim * 4 + 8 if ordered_vector_evidence else 8
        else:
            self.role_embedding = nn.Embedding(4, hidden_dim)
            if phase_core:
                self.phase_role_embedding = nn.Parameter(
                    torch.zeros(hidden_dim)
                )
            self.time_projection = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.geometry_projection = nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, hidden_dim),
                nn.GELU(),
            )
            self.left_transition = self._transition(hidden_dim, dropout)
            self.right_transition = (
                self.left_transition
                if shared_heads or shared_transition
                else self._transition(hidden_dim, dropout)
            )
            feature_dim = (
                hidden_dim * 4 + 2
                if contrast_only
                else hidden_dim * (10 if phase_core else 9) + 2
            )
        if joint_actions:
            self.joint_head = Core2Boundary._head(
                feature_dim * 2,
                hidden_dim,
                dropout,
                num_actions * num_actions,
            )
        else:
            self.left_head = Core2Boundary._head(
                feature_dim, hidden_dim, dropout, num_actions
            )
            self.right_head = (
                self.left_head
                if shared_heads
                else Core2Boundary._head(
                    feature_dim, hidden_dim, dropout, num_actions
                )
            )

    @staticmethod
    def _transition(hidden_dim, dropout):
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        return nn.TransformerEncoder(
            layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

    def _core(self, tokens, valid_mask, times, start, end, query):
        if self.core_pooling == "none":
            return torch.zeros_like(query)
        core_mask = valid_mask & (times >= start) & (times <= end)
        missing = ~core_mask.any(dim=1)
        if missing.any():
            midpoint = (start + end) / 2
            distance = (times - midpoint).abs().masked_fill(
                ~valid_mask, torch.inf
            )
            nearest = distance.argmin(dim=1)
            core_mask[missing, nearest[missing]] = True
        if self.core_pooling == "attention":
            return Core2Boundary._masked_attention_pool(
                tokens, core_mask, query
            )[0]
        return Core2Boundary._masked_mean_pool(tokens, core_mask)[0]

    def _phase_event_core(
        self,
        tokens,
        valid_mask,
        times,
        start,
        end,
        query,
        phase,
    ):
        if self.core_pooling == "none":
            return torch.zeros_like(query)
        core_mask = valid_mask & (times >= start) & (times <= end)
        missing = ~core_mask.any(dim=1)
        if missing.any():
            midpoint = (start + end) / 2
            distance = (times - midpoint).abs().masked_fill(
                ~valid_mask, torch.inf
            )
            nearest = distance.argmin(dim=1)
            core_mask[missing, nearest[missing]] = True
        position = ((times - start) / (end - start).clamp_min(1e-3)).clamp(
            0.0, 1.0
        )
        if phase == "onset":
            temporal_prior = 1.0 - position
        elif phase == "offset":
            temporal_prior = position
        else:
            raise ValueError(f"unknown event phase: {phase}")
        scores = (tokens * query[:, None]).sum(-1) / math.sqrt(
            tokens.shape[-1]
        )
        scores = scores + temporal_prior.clamp_min(0.05).log().to(
            scores.dtype
        )
        scores = scores.masked_fill(
            ~core_mask, torch.finfo(scores.dtype).min
        )
        weights = scores.softmax(dim=1) * core_mask
        return (weights[..., None] * tokens).sum(dim=1)

    @staticmethod
    def _geometry(times, valid_mask, start, end):
        duration = times.masked_fill(~valid_mask, 0.0).max(dim=1).values
        duration = duration.clamp_min(1e-3)
        start_value = start.squeeze(1)
        end_value = end.squeeze(1)
        length = (end_value - start_value).clamp_min(1e-3)
        step = (0.15 * length).clamp(1.0, 4.0)
        return torch.stack(
            [
                start_value / duration,
                end_value / duration,
                length / duration,
                step / duration,
                start_value / length,
                (duration - end_value) / length,
                (start_value > 0).to(start.dtype),
                (end_value < duration).to(start.dtype),
            ],
            dim=-1,
        )

    def _local_interaction(
        self,
        tokens,
        query,
        core,
        times,
        inside,
        outside,
        boundary,
        step,
        transition,
        orientation,
        side_core=None,
    ):
        local = inside | outside if self.use_outside else inside
        counts = local.sum(dim=1)
        width = int(counts.max().item())
        batch, _, hidden = tokens.shape
        prefix = 3 if side_core is not None else 2
        sequence = tokens.new_zeros((batch, width + prefix, hidden))
        padding = torch.ones(
            (batch, width + prefix), dtype=torch.bool, device=tokens.device
        )
        sequence[:, 0] = query + self.role_embedding.weight[0]
        sequence[:, 1] = core + self.role_embedding.weight[1]
        if side_core is not None:
            sequence[:, 2] = side_core + self.phase_role_embedding
        padding[:, :prefix] = False
        if width:
            batch_index, frame_index = local.nonzero(as_tuple=True)
            slots = (
                local.cumsum(dim=1)[batch_index, frame_index]
                + prefix
                - 1
            )
            role = torch.where(
                inside[batch_index, frame_index],
                torch.full_like(batch_index, 2),
                torch.full_like(batch_index, 3),
            )
            relative = (
                (times[batch_index, frame_index] - boundary[batch_index, 0])
                / step[batch_index, 0]
            )
            relative = (relative * orientation).clamp(-1.0, 1.0)
            temporal = torch.stack(
                [
                    relative,
                    torch.sin(math.pi * relative),
                    torch.cos(math.pi * relative),
                ],
                dim=-1,
            ).to(tokens.dtype)
            sequence[batch_index, slots] = (
                tokens[batch_index, frame_index]
                + self.role_embedding(role)
                + self.time_projection(temporal)
            )
            padding[batch_index, slots] = False
        # cuDNN SDPA has no valid plan for some masked BF16 boundary batches.
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
            enable_cudnn=False,
        ):
            interacted = transition(
                sequence,
                src_key_padding_mask=padding,
            )
        return interacted[:, :prefix].mean(dim=1)

    def _boundary_feature(
        self,
        tokens,
        query,
        core,
        times,
        inside,
        outside,
        boundary,
        step,
        transition,
        geometry,
        orientation=1.0,
        side_core=None,
    ):
        anchor = core + query
        inside_value, inside_present = Core2Boundary._masked_attention_pool(
            tokens, inside, anchor
        )
        if self.use_outside:
            outside_value, outside_present = (
                Core2Boundary._masked_attention_pool(
                    tokens, outside, anchor
                )
            )
        else:
            outside_value = torch.zeros_like(inside_value)
            outside_present = torch.zeros_like(inside_present)
        interaction = self._local_interaction(
            tokens,
            query,
            core,
            times,
            inside,
            outside,
            boundary,
            step,
            transition,
            orientation,
            side_core,
        )
        if self.contrast_only:
            reference = side_core if side_core is not None else core
            return torch.cat(
                [
                    inside_value - reference,
                    outside_value - reference,
                    inside_value - outside_value,
                    interaction,
                    inside_present,
                    outside_present,
                ],
                dim=-1,
            )
        if side_core is not None:
            return torch.cat(
                [
                    core,
                    side_core,
                    query,
                    inside_value,
                    outside_value,
                    inside_value - side_core,
                    outside_value - side_core,
                    inside_value - outside_value,
                    interaction,
                    geometry,
                    inside_present,
                    outside_present,
                ],
                dim=-1,
            )
        return torch.cat(
            [
                core,
                query,
                inside_value,
                outside_value,
                inside_value - core,
                outside_value - core,
                inside_value - outside_value,
                interaction,
                geometry,
                inside_present,
                outside_present,
            ],
            dim=-1,
        )

    def _event_support(self, tokens, query, core, valid_mask):
        if self.strict_query_support:
            normalized_tokens = F.normalize(tokens.float(), dim=-1)
            query_similarity = (
                normalized_tokens
                * F.normalize(query.float(), dim=-1)[:, None]
            ).sum(dim=-1)
            core_similarity = (
                normalized_tokens
                * F.normalize(core.float(), dim=-1)[:, None]
            ).sum(dim=-1)
            support = query_similarity * torch.sigmoid(5.0 * core_similarity)
            weight = valid_mask.to(support.dtype)
            center = (support * weight).sum(dim=1, keepdim=True) / (
                weight.sum(dim=1, keepdim=True).clamp_min(1.0)
            )
            return ((support - center) * weight).to(tokens.dtype)
        core_tokens = core[:, None].expand_as(tokens)
        query_tokens = query[:, None].expand_as(tokens)
        features = torch.cat(
            [
                tokens - core_tokens,
                tokens - query_tokens,
                tokens * core_tokens,
                tokens * query_tokens,
            ],
            dim=-1,
        )
        return self.event_support_head(features).squeeze(-1)

    def _pairwise_event_support(self, tokens, query, core, valid_mask):
        """Query-mandatory frame support used by all candidate actions."""
        normalized_tokens = F.normalize(tokens.float(), dim=-1)
        query_similarity = (
            normalized_tokens
            * F.normalize(query.float(), dim=-1)[:, None]
        ).sum(dim=-1)
        core_similarity = (
            normalized_tokens
            * F.normalize(core.float(), dim=-1)[:, None]
        ).sum(dim=-1)
        scale = self.support_logit_scale.float().exp().clamp(max=100.0)
        support = scale * query_similarity * torch.sigmoid(
            5.0 * core_similarity
        )
        weight = valid_mask.to(support.dtype)
        center = (support * weight).sum(dim=1, keepdim=True) / (
            weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        )
        return ((support - center) * weight).to(tokens.dtype)

    @staticmethod
    def _candidate_spans(start, end, step, duration):
        """Vectorized equivalent of the direction3 apply_actions contract."""
        left_delta = torch.stack((-step, torch.zeros_like(step), step), dim=1)
        right_delta = torch.stack((step, torch.zeros_like(step), -step), dim=1)
        candidate_start = (
            start[:, None, None] + left_delta[:, :, None]
        ).expand(
            -1, -1, 3
        )
        candidate_end = (
            end[:, None, None] + right_delta[:, None, :]
        ).expand(
            -1, 3, -1
        )
        candidate_start = candidate_start.clamp_min(0.0)
        candidate_start = torch.minimum(
            candidate_start, duration[:, None, None]
        )
        candidate_end = candidate_end.clamp_min(0.0)
        candidate_end = torch.minimum(
            candidate_end, duration[:, None, None]
        )
        invalid = candidate_end <= candidate_start + 0.1
        candidate_start = torch.where(
            invalid, start[:, None, None], candidate_start
        )
        candidate_end = torch.where(
            invalid, end[:, None, None], candidate_end
        )
        return candidate_start.flatten(1), candidate_end.flatten(1)

    def _pairwise_candidate_values(
        self, frame_tokens, timestamps, valid_mask, spans, return_aux=False
    ):
        tokens = self.visual_projection(frame_tokens)
        query = self.query_projection(spans["query"])
        start = spans["start"]
        end = spans["end"]
        step = (0.15 * (end - start)).clamp(1.0, 4.0)
        duration = timestamps.masked_fill(~valid_mask, 0.0).max(dim=1).values
        duration = duration.clamp_min(1e-3)
        core = self._core(
            tokens,
            valid_mask,
            timestamps,
            start[:, None],
            end[:, None],
            query,
        )
        support = self._pairwise_event_support(
            tokens, query, core, valid_mask
        )
        left_orientation = (
            -1.0 if self.intervention == "inside_outside_swap" else 1.0
        )
        right_orientation = (
            1.0 if self.intervention == "inside_outside_swap" else -1.0
        )
        if self.intervention not in ("none", "inside_outside_swap"):
            raise ValueError(
                f"unknown token interaction intervention: {self.intervention}"
            )
        current_left = self._ordered_boundary_feature(
            support,
            timestamps,
            valid_mask,
            start[:, None],
            step[:, None],
            left_orientation,
        )
        current_right = self._ordered_boundary_feature(
            support,
            timestamps,
            valid_mask,
            end[:, None],
            step[:, None],
            right_orientation,
        )
        current = torch.cat([current_left, current_right], dim=-1)
        candidate_start, candidate_end = self._candidate_spans(
            start, end, step, duration
        )
        batch = tokens.shape[0]
        repeated_support = support[:, None].expand(-1, 9, -1).reshape(
            batch * 9, -1
        )
        repeated_times = timestamps[:, None].expand(-1, 9, -1).reshape(
            batch * 9, -1
        )
        repeated_valid = valid_mask[:, None].expand(-1, 9, -1).reshape(
            batch * 9, -1
        )
        repeated_step = step[:, None].expand(-1, 9).reshape(-1, 1)
        candidate_left = self._ordered_boundary_feature(
            repeated_support,
            repeated_times,
            repeated_valid,
            candidate_start.reshape(-1, 1),
            repeated_step,
            left_orientation,
        )
        candidate_right = self._ordered_boundary_feature(
            repeated_support,
            repeated_times,
            repeated_valid,
            candidate_end.reshape(-1, 1),
            repeated_step,
            right_orientation,
        )
        candidate = torch.cat([candidate_left, candidate_right], dim=-1)
        candidate = candidate.reshape(batch, 9, -1)
        current = current[:, None].expand_as(candidate)
        pair = torch.cat(
            [current, candidate, candidate - current, candidate * current],
            dim=-1,
        )
        raw_values = self.candidate_value_head(pair).squeeze(-1)
        values = raw_values - raw_values[:, 4:5]
        if return_aux:
            return values, {
                "support": support,
                "current": current[:, 0],
                "candidate": candidate,
                "candidate_spans": torch.stack(
                    [candidate_start, candidate_end], dim=-1
                ),
            }
        return values

    @staticmethod
    def _ordered_boundary_feature(
        support_logits,
        times,
        valid_mask,
        boundary,
        step,
        orientation,
    ):
        relative = (times - boundary) / step * orientation
        local = (relative >= -1.0) & (relative <= 1.0)
        bins = (
            local & (relative < -0.5),
            local & (relative >= -0.5) & (relative < 0.0),
            local & (relative >= 0.0) & (relative < 0.5),
            local & (relative >= 0.5),
        )
        values = []
        presence = []
        for bin_mask in bins:
            mask = valid_mask & bin_mask
            weight = mask.to(support_logits.dtype)
            values.append(
                (support_logits * weight).sum(dim=1)
                / weight.sum(dim=1).clamp_min(1.0)
            )
            presence.append(mask.any(dim=1).to(support_logits.dtype))
        return torch.stack([*values, *presence], dim=-1)

    @staticmethod
    def _ordered_vector_boundary_feature(
        tokens,
        core,
        support_logits,
        times,
        valid_mask,
        boundary,
        step,
        orientation,
    ):
        relative = (times - boundary) / step * orientation
        local = (relative >= -1.0) & (relative <= 1.0)
        bins = (
            local & (relative < -0.5),
            local & (relative >= -0.5) & (relative < 0.0),
            local & (relative >= 0.0) & (relative < 0.5),
            local & (relative >= 0.5),
        )
        contrast = tokens - core[:, None]
        vectors = []
        support = []
        presence = []
        for bin_mask in bins:
            mask = valid_mask & bin_mask
            weight = mask.to(tokens.dtype)
            denominator = weight.sum(dim=1, keepdim=True).clamp_min(1.0)
            vectors.append(
                (contrast * weight[..., None]).sum(dim=1) / denominator
            )
            support.append(
                (support_logits * weight).sum(dim=1)
                / denominator.squeeze(1)
            )
            presence.append(mask.any(dim=1).to(tokens.dtype))
        return torch.cat(
            [
                *vectors,
                torch.stack(support, dim=-1),
                torch.stack(presence, dim=-1),
            ],
            dim=-1,
        )

    def boundary_features(self, frame_tokens, timestamps, valid_mask, spans):
        tokens = self.visual_projection(frame_tokens)
        query = self.query_projection(spans["query"])
        start = spans["start"][:, None]
        end = spans["end"][:, None]
        step = (0.15 * (end - start)).clamp(1.0, 4.0)
        core = self._core(
            tokens, valid_mask, timestamps, start, end, query
        )
        if self.uses_ordered_evidence:
            support_logits = self._event_support(
                tokens, query, core, valid_mask
            )
            feature_function = (
                self._ordered_vector_boundary_feature
                if self.ordered_vector_evidence
                else self._ordered_boundary_feature
            )
            prefix = (tokens, core) if self.ordered_vector_evidence else ()
            left_orientation = (
                -1.0 if self.intervention == "inside_outside_swap" else 1.0
            )
            right_orientation = (
                1.0 if self.intervention == "inside_outside_swap" else -1.0
            )
            if self.intervention not in ("none", "inside_outside_swap"):
                raise ValueError(
                    f"unknown token interaction intervention: {self.intervention}"
                )
            left = feature_function(
                *prefix,
                support_logits,
                timestamps,
                valid_mask,
                start,
                step,
                left_orientation,
            )
            right = feature_function(
                *prefix,
                support_logits,
                timestamps,
                valid_mask,
                end,
                step,
                right_orientation,
            )
            return left, right, support_logits
        if self.phase_core:
            left_event_core = self._phase_event_core(
                tokens,
                valid_mask,
                timestamps,
                start,
                end,
                query,
                "onset",
            )
            right_event_core = self._phase_event_core(
                tokens,
                valid_mask,
                timestamps,
                start,
                end,
                query,
                "offset",
            )
        else:
            left_event_core = right_event_core = None
        left_inside = valid_mask & (timestamps >= start) & (
            timestamps < start + step
        )
        left_outside = valid_mask & (timestamps >= start - step) & (
            timestamps < start
        )
        right_inside = valid_mask & (timestamps > end - step) & (
            timestamps <= end
        )
        right_outside = valid_mask & (timestamps > end) & (
            timestamps <= end + step
        )
        if self.intervention == "inside_outside_swap":
            left_inside, left_outside = left_outside, left_inside
            right_inside, right_outside = right_outside, right_inside
        elif self.intervention != "none":
            raise ValueError(
                f"unknown token interaction intervention: {self.intervention}"
            )
        geometry = (
            None
            if self.contrast_only
            else self.geometry_projection(
                self._geometry(
                    timestamps, valid_mask, start, end
                ).to(tokens.dtype)
            )
        )
        left = self._boundary_feature(
            tokens,
            query,
            core,
            timestamps,
            left_inside,
            left_outside,
            start,
            step,
            self.left_transition,
            geometry,
            1.0,
            left_event_core,
        )
        right = self._boundary_feature(
            tokens,
            query,
            core,
            timestamps,
            right_inside,
            right_outside,
            end,
            step,
            self.right_transition,
            geometry,
            -1.0 if self.canonical_boundaries else 1.0,
            right_event_core,
        )
        return left, right

    def forward(
        self,
        frame_tokens,
        timestamps,
        valid_mask,
        spans,
        return_aux=False,
    ):
        if self.pairwise_candidate_value:
            values = self._pairwise_candidate_values(
                frame_tokens,
                timestamps,
                valid_mask,
                spans,
                return_aux=return_aux,
            )
            if return_aux:
                candidate_values, aux = values
                return (candidate_values,), aux
            return (values,)
        features = self.boundary_features(
            frame_tokens, timestamps, valid_mask, spans
        )
        if self.uses_ordered_evidence:
            left, right, support_logits = features
        else:
            left, right = features
        if self.joint_actions:
            return (self.joint_head(torch.cat([left, right], dim=-1)),)
        outputs = self.left_head(left), self.right_head(right)
        if return_aux and self.uses_ordered_evidence:
            return *outputs, support_logits
        return outputs


class MetadataBoundary(nn.Module):
    """Bias control that cannot access visual or query embeddings."""

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.1,
        num_actions=3,
        factorized=False,
        joint_actions=False,
    ):
        super().__init__()
        self.joint_actions = joint_actions
        if joint_actions:
            self.joint_head = self._head(
                hidden_dim, dropout, num_actions * num_actions
            )
        else:
            self.left_head = self._head(hidden_dim, dropout, num_actions)
            self.right_head = self._head(hidden_dim, dropout, num_actions)
        self.factorized = factorized
        if factorized:
            self.left_scale_head = self._head(
                hidden_dim, dropout, len(SCALE_MULTIPLIERS)
            )
            self.right_scale_head = self._head(
                hidden_dim, dropout, len(SCALE_MULTIPLIERS)
            )

    @staticmethod
    def _head(hidden_dim, dropout, num_actions):
        return nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, frame_tokens, timestamps, valid_mask, spans):
        del frame_tokens
        start = spans["start"]
        end = spans["end"]
        features = boundary_geometry(
            timestamps, valid_mask, start, end
        )
        if self.joint_actions:
            return (self.joint_head(features),)
        directions = self.left_head(features), self.right_head(features)
        if not self.factorized:
            return directions
        return (
            *directions,
            self.left_scale_head(features),
            self.right_scale_head(features),
        )

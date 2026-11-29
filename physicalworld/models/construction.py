"""Construct world models from their configuration and input dimensions."""
from physicalworld.models.dino import FrozenDino, DinoV2Encoder, ChannelProjector, patch_grid
from physicalworld.models.proprio import ProprioceptiveEmbedding
from physicalworld.models.visual_world_model import VWorldModel, VWorldModel_PrefixContext
from physicalworld.models.vit import ViTPredictor
from physicalworld.models.vqvae import VQVAE

# Methods built here, and the methods of either family that take a Context clip.
DINOWM_METHODS = ('vanilla', 'privileged_physics', 'physical_world', 'prefix_context', 'long_history', 'tswm')
CONTEXT_METHODS = ('physical_world', 'prefix_context', 'lewm_physical_world')


def check_context(bound):
    """Require a ``context`` section exactly for the methods that take a Context clip.

    Raises:
        ValueError: ``bound.context`` disagrees with ``bound.method``.
    """
    if (bound.method in CONTEXT_METHODS) != (bound.context is not None):
        need = 'needs' if bound.method in CONTEXT_METHODS else 'takes no'
        raise ValueError(f'Method {bound.method} {need} model_cfg.context')


def sample_dimensions(sample):
    """Return the input widths a model needs to be built for one training sample.

    Args:
        sample: ``(observation, action, state)`` as yielded by the training
            datasets.

    Returns:
        ``action_dim``, ``proprio_dim``, ``context_action_dim`` and
        ``context_proprio_dim``; a width is 0 when the sample has no such input.
    """
    observation, action, _ = sample
    width = lambda key: int(observation[key].shape[-1]) if key in observation else 0  # noqa: E731
    return dict(action_dim=int(action.shape[-1]), proprio_dim=width('proprio'),
                context_action_dim=width('ctx_act'), context_proprio_dim=width('ctx_proprio'))


def input_dimensions(spec, normalization, frameskip, context):
    """Return the input widths of a model built for an environment's windows, without reading a sample.

    Equal to :func:`sample_dimensions` of the windows of models without
    Privileged Physics labels.

    Args:
        spec: Environment specification; its dataset class knows the widths.
        normalization: The training statistics.
        frameskip: Simulator steps per world-model token.
        context: Whether the samples carry Context clips.

    Returns:
        ``action_dim``, ``proprio_dim``, ``context_action_dim`` and
        ``context_proprio_dim``.
    """
    action, proprio = spec.dataset.input_widths(normalization, frameskip)
    return dict(action_dim=action, proprio_dim=proprio, context_action_dim=action if context else 0,
                context_proprio_dim=proprio if context else 0)


def build_world_model(bound, dino_weights, dimensions):
    """Construct an untrained DINO-WM-based world model.

    Args:
        bound: Model configuration (``model_cfg``); ``bound.method`` selects the
            model.
        dino_weights: Local DINOv2 weights file, or ``None`` for Torch Hub.
        dimensions: Input widths from :func:`sample_dimensions`; checkpoints
            store them under ``dimensions``.

    Returns:
        The model, with ``dimensions`` recorded on it for saving.

    Raises:
        ValueError: ``bound.method`` is not a DINO-WM method, or its Context
            settings disagree with it.
    """
    if bound.method not in DINOWM_METHODS:
        raise ValueError(f"Unknown DINO-WM method {bound.method!r}; expected one of {', '.join(DINOWM_METHODS)}")
    check_context(bound)
    encoder = FrozenDino(dino_weights)
    tswm = bound.method == 'tswm'
    embedding, decoder_class, model_class = ProprioceptiveEmbedding, VQVAE, VWorldModel
    proprio = bound.proprio
    options = dict(proprio_loss_weight=None if proprio is None else proprio.loss_weight,
                   vq_loss_weight=bound.decoder.vq_loss_weight)
    if not tswm:
        decoder_options = dict(emb_dim=encoder.emb_dim)
    else:
        from physicalworld.models.tswm.proprio import ProprioceptiveEmbedding as embedding
        from physicalworld.models.tswm.vqvae import VQVAE as decoder_class
        from physicalworld.models.tswm.world_model import VWorldModel as model_class
        layers = bound.encoder.projector_layers
        encoder = DinoV2Encoder(encoder.base_model, ChannelProjector(layers),
                                num_patches=patch_grid(bound.img_size) ** 2, agg_out_dim=bound.encoder.agg_out_dim,
                                agg_mlp_hidden_dim=bound.encoder.agg_mlp_hidden_dim)
        decoder_options = dict(conv_layers=layers)
        options['straighten_scale'] = bound.straighten_scale

    def embedder(in_chans, settings):
        layernorm = dict(use_layernorm=settings.use_layernorm) if tswm else {}
        return embedding(tubelet_size=settings.tubelet_size, in_chans=in_chans, emb_dim=settings.emb_dim, **layernorm)

    prop = embedder(dimensions['proprio_dim'], proprio) if proprio is not None and dimensions['proprio_dim'] else None
    act = embedder(dimensions['action_dim'], bound.action_encoder)
    context_dim = 0
    num_frames = bound.num_hist
    if bound.method == 'prefix_context':
        model_class = VWorldModel_PrefixContext
        num_frames = bound.context.frames + bound.num_hist
    elif bound.method == 'physical_world':
        from physicalworld.models.estimator.estimator import build_context_encoder
        from physicalworld.models.visual_world_model import VWorldModel_Context
        context = build_context_encoder(bound, dimensions)
        model_class = VWorldModel_Context
        options['ctx_encoder'] = context
        context_dim = context.output_dim
    dim = encoder.emb_dim + (prop.emb_dim if prop is not None else 0) + bound.action_encoder.emb_dim + context_dim
    settings = bound.predictor
    predictor = ViTPredictor(num_patches=patch_grid(bound.img_size) ** 2, num_frames=num_frames, dim=dim,
                             depth=settings.depth, heads=settings.heads, mlp_dim=settings.mlp_dim,
                             dim_head=settings.dim_head, dropout=settings.dropout, emb_dropout=settings.emb_dropout)
    decoder = decoder_class(in_channel=3, channel=bound.decoder.channel, n_res_block=bound.decoder.n_res_block,
                            n_res_channel=bound.decoder.n_res_channel, **decoder_options)
    model = model_class(bound.img_size, encoder, prop, act, predictor=predictor, decoder=decoder,
                        num_hist=bound.num_hist, num_pred=bound.num_pred, **options)
    if tswm:
        model.data_provenance = {'source': 'training configuration'}
    model.dimensions = dict(dimensions)
    return model

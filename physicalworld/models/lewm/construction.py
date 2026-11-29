"""Construct LeWM modules from the model configuration and input dimensions."""
from transformers import ViTConfig, ViTModel
from physicalworld.models.construction import check_context
from physicalworld.models.lewm.embedding import Embedder
from physicalworld.models.lewm.predictor import ARPredictor
from physicalworld.models.lewm.projector import MLP
from physicalworld.models.lewm.jepa import JEPA
from physicalworld.models.proprio import ProprioceptiveEmbedding

LEWM_METHODS = ('lewm', 'lewm_physical_world')


def build_model(config, dimensions):
    """Construct an untrained LeWM JEPA.

    The ViT encoder has width ``embed_dim``, GELU activations, no dropout, an
    initializer range of 0.02, a LayerNorm epsilon of 1e-12, QKV biases, no
    mask token and interpolated position encodings; its depth, heads and MLP
    ratio come from ``config.encoder``. The predictor's width is the embedding
    width: ``embed_dim``, plus the proprio embedding when there is one, plus the
    Context token for LeWM Context. Its actions are conditioned through the
    action embedding of width ``action_encoder.emb_dim``.

    Args:
        config: Model configuration (``model_cfg``); ``config.method`` is
            ``lewm`` or ``lewm_physical_world``.
        dimensions: Input widths (``action_dim``, ``proprio_dim``,
            ``context_action_dim``, ``context_proprio_dim``); checkpoints store
            them under ``dimensions``.

    Returns:
        The model, with ``dimensions`` recorded on it for saving.

    Raises:
        ValueError: ``config.method`` is not a LeWM method, or its Context
            settings disagree with it.
    """
    if config.method not in LEWM_METHODS:
        raise ValueError(f"Unknown LeWM method {config.method!r}; expected one of {', '.join(LEWM_METHODS)}")
    check_context(config)
    visual_dim = config.embed_dim
    settings = config.encoder
    encoder_config = ViTConfig(
        image_size=config.img_size, patch_size=settings.patch_size,
        num_channels=3, hidden_size=visual_dim, num_hidden_layers=settings.depth,
        num_attention_heads=settings.heads, intermediate_size=settings.mlp_ratio * visual_dim,
        hidden_act='gelu', hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        initializer_range=0.02, layer_norm_eps=1e-12, qkv_bias=True)
    encoder_config.interpolate_pos_encoding = True
    encoder = ViTModel(encoder_config, add_pooling_layer=False, use_mask_token=False)
    proprio = None
    width = visual_dim
    if config.proprio is not None and dimensions['proprio_dim']:
        proprio = ProprioceptiveEmbedding(tubelet_size=config.proprio.tubelet_size, in_chans=dimensions['proprio_dim'],
                                          emb_dim=config.proprio.emb_dim)
        width += proprio.emb_dim
    model_class = JEPA
    options = {}
    predictor_width = width
    if config.method == 'lewm_physical_world':
        from physicalworld.models.lewm.context import ContextJEPA, build_context
        model_class = ContextJEPA
        options['ctx_encoder'] = build_context(config, dimensions)
        predictor_width += options['ctx_encoder'].output_dim
    predictor = config.predictor
    action = config.action_encoder
    model = model_class(
        encoder=encoder,
        predictor=ARPredictor(num_frames=config.num_hist, input_dim=predictor_width, hidden_dim=predictor_width,
                              output_dim=predictor_width, depth=predictor.depth, heads=predictor.heads,
                              dim_head=predictor.dim_head, mlp_dim=predictor.mlp_dim, dropout=predictor.dropout,
                              emb_dropout=predictor.emb_dropout, condition_dim=action.emb_dim),
        action_encoder=Embedder(input_dim=dimensions['action_dim'], smoothed_dim=action.smoothed_dim,
                                emb_dim=action.emb_dim, mlp_scale=action.mlp_scale),
        projector=MLP(visual_dim, config.projector.hidden_dim, visual_dim),
        pred_proj=MLP(predictor_width, config.pred_proj.hidden_dim, width),
        proprio_encoder=proprio, visual_dim=visual_dim,
        proprio_loss_weight=None if proprio is None else config.proprio.loss_weight, **options)
    model.dimensions = dict(dimensions)
    return model

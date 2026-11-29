"""One frozen Context estimate per target, expressed in world-model physics input coordinates."""
import torch

from physicalworld.datasets.context import clip_steps
from physicalworld.models.estimator.estimator import convert_physics


class EstimatedPhysics:
    """Cache a target's fixed estimate across observations, feedback and goals.

    Args:
        estimator: Frozen physics estimator.
        payload: The estimator checkpoint: ``config``, ``physics`` and ``input_normalization``.
        collection: Collection the Context clips are read from.
        records: Context clip of each target episode.
        read_context: The environment's clip reader.
        physics_mean: Physics statistics of the world model the estimates condition.
        physics_std: See ``physics_mean``.
    """
    def __init__(self,estimator,payload,collection,records,read_context,physics_mean,physics_std):
        self.estimator = estimator.eval().requires_grad_(False)
        self.payload = payload
        self.collection = collection
        self.records = records
        self.read_context = read_context
        self.physics_mean = physics_mean
        self.physics_std = physics_std
        self.normalization = {key:torch.tensor(value) for key,value in payload['input_normalization'].items()}
        self.cache = {}
        self.estimates = {}

    @torch.inference_mode()
    def __getitem__(self,episode):
        if episode not in self.cache:
            record = self.records[episode]
            config = self.payload['config']
            frames, frameskip = config['context']['frames'], config['frameskip']
            context = self.read_context(self.collection,record,clip_steps(frames,frameskip),frameskip,
                                        config['img_size'],self.normalization)
            device = next(self.estimator.parameters()).device
            prediction = self.estimator({key:value[None].to(device) for key,value in context.items()})[0].cpu()
            physics = self.payload['physics']
            condition = convert_physics(prediction,physics['mean'],physics['std'],self.physics_mean,self.physics_std)
            self.cache[episode] = condition
            self.estimates[episode] = dict(record,prediction=prediction.tolist(),physics_input=condition.tolist(),
                                           physical_value=(condition*self.physics_std+self.physics_mean).tolist(),
                                           context_frames=frames,frameskip=frameskip)
        return self.cache[episode]

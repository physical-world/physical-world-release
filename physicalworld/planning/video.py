"""Control-aligned four-panel videos for visual world model planning."""
from pathlib import Path
import numpy as np
import torch

@torch.inference_mode()
def planning_video(path, model, initial, actions, recorded, planned, goal, *, frameskip, fps):
    """Open-loop imagination from the initial observation and executed controls."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import get_data_path
    import imageio_ffmpeg
    imagined = None
    if model.decoder is not None:
        latent, _ = model.rollout(initial, actions)
        decoded, _ = model.decode_obs(latent)
        imagined = ((decoded['visual'][0] + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
    font = ImageFont.truetype(str(Path(get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 16)
    # Four panels side by side below a 60-pixel title band.
    height, width = planned[0].shape[:2]
    size = (4 * width, height + 60)
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=fps, macro_block_size=1, output_params=['-crf', '18'])
    writer.send(None)
    for step, frame in enumerate(planned):
        canvas = Image.new('RGB', size, 'white')
        draw = ImageDraw.Draw(canvas)
        panels = [('GT recorded', recorded[min(step, len(recorded)-1)], f't={min(step,len(recorded)-1)}' + (' (held)' if step >= len(recorded) else '')),
                  ('Planned Env', frame, f't={step}'),
                  ('WM imagination', np.zeros_like(frame) if imagined is None else imagined[min(step // frameskip, len(imagined)-1)],
                   'unavailable: no decoder' if imagined is None else f'token t={min(step//frameskip,len(imagined)-1)*frameskip}' + (' (held)' if step % frameskip or step//frameskip >= len(imagined) else '')),
                  ('Fixed goal', goal, 'fixed target')]
        for column, (title, pixels, label) in enumerate(panels):
            canvas.paste(Image.fromarray(pixels), (column*width, 60))
            draw.text((column*width+6, 6), title, fill='black', font=font)
            draw.text((column*width+6, 31), label, fill='black', font=font)
            if column:
                draw.line((column*width, 0, column*width, size[1]), fill='red', width=2)
        writer.send(np.array(canvas))
    writer.close()

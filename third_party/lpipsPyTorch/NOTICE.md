# Vendored LPIPS implementation

Upstream: https://github.com/S-aiueo32/lpips-pytorch, revision `016e0ae19ceff83450590738948941a7eb9b95b7`, BSD 2-Clause License (see LICENSE).

Modifications: VGG16 is built with the torchvision `IMAGENET1K_V1` weights, and the spatially pooled, summed layer distances are averaged across the batch.

"""Model size and logit the stub graphs share with their tests."""

from image_size import ImageSize

SIZE: int = 32
IMAGE_SIZE: ImageSize = ImageSize(width=SIZE, height=SIZE)
CONFIDENT: float = 10.0

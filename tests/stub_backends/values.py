"""Model size and logit the stub models share with their tests."""

from image_tools import ImageSize

SIZE: int = 32
IMAGE_SIZE: ImageSize = ImageSize(width=SIZE, height=SIZE)
CONFIDENT: float = 10.0

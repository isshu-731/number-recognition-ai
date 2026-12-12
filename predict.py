import sys
import numpy as np
from PIL import Image, ImageOps
from network import forward

picture = Image.open(sys.argv[1])
picture = ImageOps.exif_transpose(picture).convert("L")
pixels = np.array(picture, dtype=np.float32)

if np.median(pixels) > 127:
    pixels = 255 - pixels
pixels = np.clip(pixels - np.median(pixels), 0, None)
pixels[pixels < pixels.max() * 0.3] = 0

rows, cols = np.nonzero(pixels)
digit = pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

small = Image.fromarray(digit.astype(np.uint8))
small = ImageOps.contain(small, (20, 20))
canvas = Image.new("L", (28, 28), 0)
canvas.paste(small, ((28 - small.width) // 2, (28 - small.height) // 2))

image = np.array(canvas, dtype=np.float32).reshape(1, 784)
image /= image.max()

net = dict(np.load("brain.npz"))
output = forward(net, image)[1]
print("I think it is:", output.argmax())
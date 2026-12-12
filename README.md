# Fruit Detection: Ripe or Rotten?

A convolutional neural network that looks at a photo of an apple or a tomato and says whether it is **ripe** or **rotten**. Group 13 course project; the full write-up is in `Final Report (1).docx`.

**Project page:** https://danecono2016.github.io/fruit-detection/

## The problem

Sorting produce by hand is slow and inconsistent: one tired worker misses a rotting tomato that spoils the rest of the crate. A camera and a trained model can grade every piece the same way, all day. This project tests how well a standard CNN can do that with a small, mixed dataset of two fruits.

The model has to tell apart four classes:

| Class | What it looks like |
|---|---|
| `ripeapples` | Firm, even colour, glossy skin |
| `rottenapples` | Brown patches, wrinkling, mould |
| `ripetomatoes` | Uniform red, smooth skin |
| `rottentomatoes` | Dark soft spots, split skin, mould |

## Data

Images were uploaded to Kaggle as the `danniee/foodclass` dataset and downloaded into Colab:

```
datasets/
├── train/   ripeapples · ripetomatoes · rottenapples · rottentomatoes
└── test/    ripeapples · ripetomatoes · rottenapples · rottentomatoes
```

10% of the training images are held out for validation. All images are rescaled to 0 to 1.

## Method

- **Model:** DenseNet121 pre-trained on ImageNet (transfer learning), with a new classification head for the four classes.
- **Training:** Adam optimiser, categorical cross-entropy loss, Keras `ImageDataGenerator` with `flow_from_directory`.
- **Output:** the trained model is saved as `model.h5`.

## Result

On the held-out test folder the final run reached **73.8% test accuracy** across the four classes. The notebook also plots the loss and accuracy curves and draws the network layers.

## Run it

The notebook is written for **Google Colab** (free GPU).

1. Open `Food_Class_Gp_13_Danumuli.ipynb` in Colab.
2. Get your own Kaggle API token: Kaggle → Settings → API → *Create New Token*. This downloads `kaggle.json`.
3. Run the cells in order. When the upload prompt appears (around cell 116), upload **your** `kaggle.json`. Never commit it to Git.
4. Training saves `model.h5`.

## Use the model on your own photos

Remove the triple quotes around the prediction cell (around cell 133) and run it, or use this in any Python environment with TensorFlow:

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

classes = ["ripeapples", "ripetomatoes", "rottenapples", "rottentomatoes"]  # alphabetical, as flow_from_directory orders them
model = tf.keras.models.load_model("model.h5")

img = image.load_img("my_tomato.jpg", target_size=(240, 240))
x = np.expand_dims(image.img_to_array(img) / 255.0, 0)
probs = model.predict(x)[0]
print(classes[int(np.argmax(probs))], f"{probs.max():.2f}")
```

The final notebook trains at 240 × 240; match `target_size` to the training cell if you change it.

## Deploy as a small web app (optional)

To let anyone try it from a browser, wrap the prediction code in a Gradio app and host it free on Hugging Face Spaces:

```python
# app.py
import gradio as gr, numpy as np, tensorflow as tf
classes = ["ripeapples", "ripetomatoes", "rottenapples", "rottentomatoes"]
model = tf.keras.models.load_model("model.h5")

def predict(img):
    x = np.expand_dims(tf.image.resize(img, (240, 240)).numpy() / 255.0, 0)
    p = model.predict(x)[0]
    return {c: float(v) for c, v in zip(classes, p)}

gr.Interface(predict, gr.Image(), gr.Label(num_top_classes=4), title="Ripe or rotten?").launch()
```

Create a new Space (SDK: Gradio), upload `app.py`, `model.h5` and a `requirements.txt` containing `tensorflow` and `gradio`, and the Space builds and serves it.

## What I'd improve

- More images per class, especially rotten apples, and photos taken under different light.
- Fine-tune the top DenseNet blocks instead of only the new head.
- Report per-class precision and recall and a confusion matrix, not only accuracy.

## Tools

Python, TensorFlow / Keras, DenseNet121, Google Colab, Kaggle API.

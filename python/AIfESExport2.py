

from aifes import keras2aifes
from tensorflow.keras.models import load_model
model = load_model("neural_model1BAcc88.h5")


keras2aifes.convert_to_fnn_f32_express(
        model,
        "./AIfES_model_neural_model1B",
        True,
    )
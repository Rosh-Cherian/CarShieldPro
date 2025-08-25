import os
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model # type: ignore
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # type: ignore
import matplotlib.pyplot as plt

def preprocess_image(img_path, height, width):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_bmp(img, channels=3)

    cropped_image = tf.image.crop_to_bounding_box(
        img,
        offset_height=30,
        offset_width=350,
        target_height=height,
        target_width=width
    )

    resized_image = tf.image.resize(cropped_image, [height, width])
    normalized_image = resized_image / 255.0

    return normalized_image

main_path = 'Images'
imgs = []
labels = []
height, width = 350, 350

for cls in os.listdir(main_path):
    cls_path = os.path.join(main_path, cls)
    for img in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img)
        imgs.append(preprocess_image(img_path, height, width).numpy())
        labels.append(cls)

encoded_labels = LabelEncoder().fit_transform(labels)

imgs = np.array(imgs, dtype=np.float32)
encoded_labels = np.array(encoded_labels, dtype=np.float32)

# model = Sequential([
#     Conv2D(32, (3, 3), activation='relu', input_shape=(height, width, 3)),
#     MaxPooling2D(pool_size=(2, 2)),
#     Conv2D(64, (3, 3), activation='relu'),
#     MaxPooling2D(pool_size=(2, 2)),
#     Conv2D(128, (3, 3), activation='relu'),
#     MaxPooling2D(pool_size=(2, 2)),
#     Flatten(),
#     Dense(128, activation='relu'),
#     Dropout(0.5),
#     Dense(3, activation='softmax')
# ])

# model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

X_train, X_test, y_train, y_test = train_test_split(imgs, encoded_labels, test_size=0.1)

# model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# model.save('detector_model.h5')

model = load_model('detector_model.h5')

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f'Test accuracy: {test_acc}')

class_names = ['Fake Signal High Gain', 'Fake Signal Low Gain', 'Real Signal']

prediction = model.predict(X_test)

for i in range(5):
    plt.title(f'Predicted: {class_names[np.argmax(prediction[i])]}\nActual: {class_names[int(y_test[i])]}')
    plt.imshow(imgs[0])
    plt.axis('off')
    plt.show()

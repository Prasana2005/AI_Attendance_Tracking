from flask import Flask, request, jsonify
import face_recognition
import numpy as np
import faiss
import pickle
from PIL import Image, ImageDraw, ImageFont
import base64
import io

app = Flask(__name__)

index = faiss.read_index("faces.index")

with open("names.pkl", "rb") as f:
    names = pickle.load(f)


@app.route("/process-attendance", methods=["POST"])
def process_attendance():

    if "group_image" not in request.files:
        return jsonify({"error": "No group image uploaded"}), 400

    group_image_file = request.files["group_image"]
    pil_original = Image.open(group_image_file).convert("RGB")
    group_image = np.array(pil_original)

    # ✅ Safe detection level
    face_locations = face_recognition.face_locations(
        group_image,
        number_of_times_to_upsample=2,   # Balanced
        model="hog"
    )

    # ✅ Slightly stronger encoding
    face_encodings = face_recognition.face_encodings(
        group_image,
        face_locations,
        num_jitters=2
    )

    draw = ImageDraw.Draw(pil_original)

    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except:
        font = ImageFont.load_default()

    recognized_students = set()
    final_labels = []

    threshold = 0.50  # Slightly relaxed for better recall

    for face_encoding in face_encodings:

        face_encoding_np = np.array([face_encoding]).astype("float32")
        faiss.normalize_L2(face_encoding_np)

        D, I = index.search(face_encoding_np, k=1)

        similarity = D[0][0]
        idx = I[0][0]

        if similarity > threshold:
            candidate = names[idx]

            if candidate not in recognized_students:
                recognized_students.add(candidate)
                label = candidate
            else:
                label = "UK"
        else:
            label = "UK"

        final_labels.append(label)

    absent_students = [
        student for student in set(names)
        if student not in recognized_students
    ]

    for (top, right, bottom, left), label in zip(face_locations, final_labels):

        draw.rectangle(
            ((left, top), (right, bottom)),
            outline=(0, 200, 0),
            width=3
        )

        draw.rectangle(
            ((left, bottom - 40), (right, bottom)),
            fill=(0, 200, 0)
        )

        draw.text(
            (left + 6, bottom - 36),
            label,
            fill=(0, 0, 0),
            font=font
        )

    buffered = io.BytesIO()
    pil_original.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return jsonify({
        "presentStudents": list(recognized_students),
        "absentStudents": absent_students,
        "totalFaces": len(face_locations),
        "recognizedFaces": len(recognized_students),
        "processedImage": img_str
    })


if __name__ == "__main__":
    app.run(port=5001, debug=True)
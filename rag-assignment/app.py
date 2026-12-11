from flask import Flask, jsonify, render_template, request

import rag

app = Flask(__name__)

MAX_QUESTION_LENGTH = 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Question cannot be empty."}), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify({"error": f"Question is too long (max {MAX_QUESTION_LENGTH} characters)."}), 400

    try:
        result = rag.generate_answer(question)
    except KeyError as e:
        return jsonify({"error": f"Missing environment variable: {e.args[0]}"}), 500
    except Exception as e:
        app.logger.exception("Error while answering")
        return jsonify({"error": f"Could not get an answer ({type(e).__name__}). Check the server log."}), 500

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)

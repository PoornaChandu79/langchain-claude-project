"""
app.py — Flask backend for Router Chain UI
Run: python3 app.py
Then open: http://localhost:5000
"""

import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory

os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch

# ── Setup ──────────────────────────────────────────
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash-lite",
    temperature=0.4,
    max_output_tokens=300,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)
parser = StrOutputParser()

# ── Chains ─────────────────────────────────────────
support_chain = PromptTemplate(
    input_variables=["message"],
    template=(
        "You are a customer support assistant.\n"
        "Respond professionally and suggest a resolution.\n\n"
        "Message:\n{message}"
    ),
) | llm | parser

sales_chain = PromptTemplate(
    input_variables=["message"],
    template=(
        "You are a sales representative.\n"
        "Respond warmly with pricing and feature details.\n\n"
        "Message:\n{message}"
    ),
) | llm | parser

tech_chain = PromptTemplate(
    input_variables=["message"],
    template=(
        "You are a technical support engineer.\n"
        "Give a clear troubleshooting step or explanation.\n\n"
        "Message:\n{message}"
    ),
) | llm | parser

router_chain = PromptTemplate(
    input_variables=["message"],
    template=(
        "Classify this message into exactly one word — Support, Sales, or Technical:\n\n"
        "Message:\n{message}\n\n"
        "Return only the single category word."
    ),
) | llm | parser

def make_router(original_message: str):
    return RunnableBranch(
        (lambda x: "support" in x.lower(),  lambda _: support_chain.invoke({"message": original_message})),
        (lambda x: "sales"   in x.lower(),  lambda _: sales_chain.invoke({"message": original_message})),
        (lambda x: "technical" in x.lower() or "tech" in x.lower(), lambda _: tech_chain.invoke({"message": original_message})),
        lambda _: support_chain.invoke({"message": original_message}),
    )

# ── Flask App ───────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/route", methods=["POST"])
def route_message():
    data = request.get_json()
    msg = data.get("message", "").strip()
    if not msg:
        return jsonify({"error": "Empty message"}), 400

    try:
        category = router_chain.invoke({"message": msg}).strip()
        router   = make_router(msg)
        response = router.invoke(category)
        return jsonify({"category": category, "response": response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n🔗 Router Chain running at http://localhost:8080\n")
    app.run(debug=True, port=8080)


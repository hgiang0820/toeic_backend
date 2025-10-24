import os
import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv

load_dotenv()

cred_path = os.getenv("FIREBASE_CREDENTIALS")

if not firebase_admin._apps:  # tránh init nhiều lần
    cred = credentials.Certificate(cred_path)
    firebase_admin.initialize_app(cred)

db = firestore.client()

def get_pending_results():
    docs = db.collection("results").where("status", "==", "pending").stream()
    return [doc for doc in docs]

def update_result(doc_id, feedback):
    db.collection("results").document(doc_id).update({
        "feedback": feedback,
        "status": "done"
    })

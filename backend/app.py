from fastapi import FastAPI

app = FastAPI(title="OceanInsight Platform")


@app.get("/")
def home():
    return {
        "message": "Welcome to OceanInsight Marine Research Platform"
    }
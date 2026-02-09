from urllib import request
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.templating import Jinja2Templates
import pandas as pd

from app.nlp import analyze_reviews


app = FastAPI()

templates = Jinja2Templates(directory="app/templates")


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    if not file or not file.filename:

       return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "error": "Please upload a CSV file before analyzing."
        }
    )








    df = pd.read_csv(file.file)

    result = analyze_reviews(df)
    

    if result['pos'] > result['neg']:
        overall = "Positive"
    elif result['neg'] > result['pos']:
        overall = "Negative"
    else:
        overall = "Mixed"





    return templates.TemplateResponse(
    "index.html",
    {
        "request": request,
        "count": result["count"],
        "pos": result["pos"],
        "neg": result["neg"],
        "neu": result["neu"],
        "summary": result["summary"],
        "overall": overall
    }
)


print("NLP models loaded successfully")




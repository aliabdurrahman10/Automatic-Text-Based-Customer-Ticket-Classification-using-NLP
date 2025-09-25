# app.py
# Gradio app with two tabs: Predict and EDA

import os
import gradio as gr
from prediction import predict_one
from eda import summarize_csv

TITLE = "IT Support Ticket Triage – LSTM (GC7)"
DESC = (
    "Enter your complaint, we will send your complaint to the relevant department."
    
)

with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESC)

    with gr.Tab("Predict"):
        inp = gr.Textbox(lines=6, label="Ticket text", placeholder="Type ticket text here…")
        out = gr.Textbox(label="Related Department", interactive=False)  # hanya teks (label)
        gr.Button("Submit").click(fn=predict_one, inputs=inp, outputs=out)

    with gr.Tab("EDA"):
        gr.Markdown("Upload CSV dengan kolom `Body` (opsional `Department5`).")
        f = gr.File(label="CSV file", file_types=[".csv"])
        out2 = gr.JSON(label="Summary")
        f.upload(fn=summarize_csv, inputs=f, outputs=out2)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))

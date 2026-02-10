import gradio as gr

def predict(text):
    return f"You typed: {text}"

demo = gr.Interface(
    fn=predict,
    inputs="text",
    outputs="text"
)

demo.launch(server_name="0.0.0.0", server_port=7860)

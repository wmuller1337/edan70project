import os
import gradio as gr
from predict import predict_texts, scrape_url_to_file


def classify_input(input_text, url):
    text_to_analyze = ""

    # 1. Fetch text from URL if provided, else use input text
    if url and url.strip():
        try:
            temp_file = "temp_scraped_article.txt"
            scrape_url_to_file(url.strip(), output_path=temp_file)
            with open(temp_file, "r", encoding="utf-8") as f:
                text_to_analyze = f.read().strip()
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception as e:
            raise gr.Error(f"Could not scrape URL: {e}")
    elif input_text and input_text.strip():
        text_to_analyze = input_text.strip()
    else:
        raise gr.Error("Please enter either text or a URL.")

    # 2. Run prediction
    try:
        result = predict_texts(
            [text_to_analyze], model_path="./model/denial_clf.joblib"
        )[0]
    except Exception as e:
        raise gr.Error(f"Classification error: {e}")

    # 3. Format for Gradio Label
    denial_prob = result["denial_prob"]
    probs = {"Climate Denial": denial_prob, "Non-Denial": 1.0 - denial_prob}

    preview = text_to_analyze[:400] + (
        "..." if len(text_to_analyze) > 400 else ""
    )
    return preview, probs


# Gradio UI
with gr.Blocks(title="Climate Denial Classifier") as demo:
    gr.Markdown("# Climate Denial Classifier")
    gr.Markdown(
        "Paste an article text or enter a URL to analyze the text with the model."
    )

    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                lines=8,
                label="Article Text",
                placeholder="Paste text here...",
            )
            input_url = gr.Textbox(
                label="Or Article URL",
                placeholder="https://example.com/article",
            )
            btn = gr.Button("Classify", variant="primary")

        with gr.Column():
            output_label = gr.Label(label="Result & Probability")
            output_preview = gr.Textbox(
                label="Analyzed text (preview)", lines=4, interactive=False
            )

    btn.click(
        fn=classify_input,
        inputs=[input_text, input_url],
        outputs=[output_preview, output_label],
    )

if __name__ == "__main__":
    demo.launch()
import gradio as gr
from transformers import pipeline

# Load GPT-2 model
generator = pipeline("text-generation", model="gpt2")


def generate_story(story_type, prompt, max_length, temperature, num_return_sequences):
    # Story templates
    templates = {
        "Space Story": "Write a futuristic sci-fi story: ",
        "Horror Story": "Write a scary horror story: ",
        "Motivational Paragraph": "Write an inspiring motivational paragraph: "
    }

    # Combine template with user prompt
    final_prompt = templates[story_type] + prompt

    # Generate text
    result = generator(
        final_prompt,
        max_length=max_length,
        temperature=temperature,
        num_return_sequences=num_return_sequences,
        do_sample=True
    )

    # Format output
    output = ""

    for i, story in enumerate(result, start=1):
        output += f"--- Generated Text {i} ---\n\n"
        output += story["generated_text"] + "\n\n"

    return output


# Gradio UI
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown(
        """
        # AI Story Generator
        
        Generate creative stories and paragraphs using GPT-2.
        """
    )

    with gr.Row():
        story_type = gr.Dropdown(
            choices=[
                "Space Story",
                "Horror Story",
                "Motivational Paragraph"
            ],
            label="Select Content Type",
            value="Space Story"
        )

    prompt = gr.Textbox(
        label="Enter Your Prompt",
        placeholder="Example: In the year 2050, robots started..."
    )

    with gr.Row():
        max_length = gr.Slider(
            minimum=50,
            maximum=300,
            value=120,
            step=10,
            label="Max Length"
        )

        temperature = gr.Slider(
            minimum=0.1,
            maximum=1.5,
            value=0.9,
            step=0.1,
            label="Temperature"
        )

    num_return_sequences = gr.Slider(
        minimum=1,
        maximum=3,
        value=1,
        step=1,
        label="Number of Outputs"
    )

    generate_btn = gr.Button("Generate")

    output = gr.Textbox(
        label="Generated Output",
        lines=20
    )

    generate_btn.click(
        fn=generate_story,
        inputs=[
            story_type,
            prompt,
            max_length,
            temperature,
            num_return_sequences
        ],
        outputs=output
    )

# Run app
app.launch()
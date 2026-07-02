# Presentation Script

## Opening

Our project is a vision-language assistant for image understanding. The system accepts an image, generates an English caption, translates the caption into French, and can answer questions about the visual content.

## Theory

The project is based on transformer models. Transformers use attention mechanisms to decide which parts of the input are most relevant. In vision-language learning, the model must connect visual regions with natural-language tokens.

## Model choice

We used BLIP for image captioning and visual question answering because it is designed for both vision-language understanding and generation. For multilingual output, we used an English-to-French Transformer translation model.

## Demo

First, we upload an image. The model generates an English caption. Then the translation module produces a French caption. Next, we ask a question about the image and the VQA model generates an answer.

## Evaluation

We evaluated captions using BLEU and ROUGE-L, and optionally BERTScore. We also used human evaluation because automatic metrics do not fully capture semantic correctness.

## Limitations

The system can hallucinate objects, make counting mistakes, miss small details, and produce imperfect translations. These limitations are common in vision-language systems and are important to discuss honestly.

## Closing

This project demonstrates how computer vision and natural language processing can be combined into an interactive multimodal AI assistant.

# System Architecture

## Full pipeline

```mermaid
flowchart LR
    A[User uploads image] --> B[Image preprocessing]
    B --> C[BLIP captioning model]
    C --> D[English caption]
    D --> E[English to French translation]
    E --> F[French caption]
    B --> G[BLIP VQA model]
    H[User question] --> G
    G --> I[Answer]
```

## Captioning model concept

```mermaid
flowchart TD
    A[Input image] --> B[Vision encoder]
    B --> C[Visual features]
    C --> D[Transformer text decoder]
    D --> E[Caption tokens]
    E --> F[Final caption]
```

## VQA model concept

```mermaid
flowchart TD
    A[Input image] --> C[Vision-language model]
    B[Question text] --> C
    C --> D[Generated answer]
```

## What to explain in presentation

- The image is converted into visual features by a visual encoder.
- The text decoder generates words one token at a time.
- Attention helps the model connect generated words to relevant visual features.
- VQA adds a question as textual context, forcing the model to focus on image regions related to that question.
- Translation is a separate sequence-to-sequence Transformer model.

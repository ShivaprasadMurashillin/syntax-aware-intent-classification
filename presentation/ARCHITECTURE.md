    # Intent Classification Architecture

    ## System Overview

    A syntax-aware intent classifier that fuses transformer embeddings with dependency graph representations for robust intent prediction and out-of-scope (OOS) detection.

    ---

    ## Detailed Architecture Description

    ### 1. **Input Layer**
    - **Input:** Raw text utterance (e.g., "Book a flight from Boston to Seattle")
    - **Form:** String

    ### 2. **Text Processing & Tokenization**
    - **Tokenizer:** RoBERTa BPE tokenizer (via HuggingFace transformers)
    - **Output:** Subword tokens + attention mask

    ### 3. **Parallel Embedding Paths**

    #### Path A: Semantic Embeddings (Transformer)
    1. **Encoder:** RoBERTa-base (12 layers, 768 hidden dim)
    2. **Input:** Subword tokens + position embeddings + segment embeddings
    3. **Processing:** Transformer attention blocks
    4. **Output:** Contextualized token embeddings (768-dim per token)
    5. **Head Pooling:** Use [CLS] token or mean pooling to get sentence-level semantic representation

    #### Path B: Syntactic Embeddings (Dependency GNN)
    1. **Dependency Parser:** spaCy en_core_web_sm
    - Parses utterance → dependency tree (head-child relations)
    - Caches parses for efficiency
    2. **Graph Construction:** 
    - Nodes = words aligned with RoBERTa tokens
    - Edges = dependency arcs (directed, bidirectional adjacency matrix)
    - Self-loops = identity (node connects to itself)
    3. **Graph Neural Network (GNN):** 2-layer message passing
    - Layer 1: Aggregate from neighbors → hidden representation (256-dim)
    - Layer 2: Aggregate again → refined representation (256-dim)
    - Activation: ReLU
    - Node-level → sentence-level: pooling (mean or max)

    ### 4. **Fusion & Classification**
    1. **Fusion:** Concatenate or add semantic + syntactic embeddings
    - Semantic: 768-dim
    - Syntactic: 256-dim
    - Fused: 1024-dim (if concat) or gated fusion
    2. **Classification Head:** 
    - Input: Fused embedding
    - Hidden: 512-dim (optional)
    - Output: Logits over intent classes (softmax probabilities)
    3. **Intent Prediction:** argmax over logits

    ### 5. **OOS Detection**
    - **Method:** Max-softmax confidence threshold
    - **Scoring:** confidence_score = max(softmax(logits))
    - **Decision:** 
    - If confidence_score < threshold (default 0.7) → **OOS**
    - Else → **In-scope** with predicted intent

    ### 6. **Output**
    - **Fields:**
    - `predicted_intent`: Intent label (e.g., "book_flight")
    - `confidence`: Max softmax probability (0.0–1.0)
    - `oos_flag`: Boolean (True if OOS)
    - `all_logits`: Raw scores for all intents (optional)

    ---

    ## Mermaid Architecture Diagram

    ```mermaid
    graph TD
        A["📝 Input Text<br/>e.g. 'Book a flight'"] --> B["🔤 Tokenization<br/>RoBERTa BPE"]
        B --> C["🌳 Parallel Processing"]
        
        C --> D["Semantic Path"]
        C --> E["Syntactic Path"]
        
        D --> D1["Dependency Parser<br/>spaCy en_core_web_sm"]
        D1 --> D2["Parse Tree<br/>head-child edges"]
        D2 --> D3["Graph Construction<br/>Nodes=words, Edges=arcs"]
        D3 --> D4["GNN Layer 1<br/>Message Passing"]
        D4 --> D5["GNN Layer 2<br/>Message Passing"]
        D5 --> D6["Syntactic Embedding<br/>256-dim"]
        
        E --> E1["RoBERTa Encoder<br/>12 Transformer Layers"]
        E1 --> E2["Contextual Embeddings<br/>768-dim per token"]
        E2 --> E3["Pooling<br/>CLS or Mean"]
        E3 --> E4["Semantic Embedding<br/>768-dim"]
        
        D6 --> F["🔗 Fusion Layer<br/>Concat/Add"]
        E4 --> F
        
        F --> G["1024-dim Fused Repr"]
        G --> H["Classification Head"]
        H --> I["Intent Logits<br/>Softmax"]
        
        I --> J["🎯 Intent Prediction<br/>argmax"]
        I --> K["📊 Confidence Score<br/>max softmax"]
        
        K --> L{"Confidence<br/>< threshold?"}
        L -->|Yes| M["🚫 OOS<br/>Out-of-Scope"]
        L -->|No| N["✅ In-Scope<br/>Intent Predicted"]
        
        M --> O["Output:<br/>Intent Label<br/>Confidence<br/>OOS Flag"]
        N --> O
    ```

    ---

    ## Data Flow Example

    **Input:** "Book a flight from Boston to Seattle"

    **Semantic Path:**
    - Tokens: `[Book, a, flight, from, Boston, to, Seattle]`
    - RoBERTa encodes each in context → 7 × 768 tensor
    - Pool [CLS] token → 768-dim semantic vector

    **Syntactic Path:**
    - Dependencies: `Book →(nsubj) flight, flight →(det) a, flight →(case) from, ...`
    - Graph: nodes=[Book, a, flight, from, Boston, to, Seattle], edges=[(2,0), (2,1), ...]
    - GNN aggregates: neighbors' features → refined 256-dim per node
    - Pool nodes → 256-dim syntactic vector

    **Fusion:**
    - Concatenate: [semantic_768; syntactic_256] → 1024-dim
    - Pass through classification head

    **Output:**
    - Intent: `book_flight` (ID: 53)
    - Confidence: 0.98
    - OOS: False

    ---

    ## Key Hyperparameters

    | Component | Parameter | Value |
    |-----------|-----------|-------|
    | Encoder | Model | RoBERTa-base |
    | | Hidden dim | 768 |
    | | Layers | 12 |
    | GNN | Hidden dim | 256 |
    | | Layers | 2 |
    | Classification | Fusion method | Concatenation |
    | OOS | Threshold | 0.7 |
    | Training | Batch size | 16 |
    | | Learning rate (encoder) | 2e-5 |
    | | Learning rate (other) | 1e-4 |
    | | Epochs | 5 |

    ---

    ## How to Use This with ChatGPT/Gemini

    See the file: `PROMPT_FOR_AI.md` in this directory.

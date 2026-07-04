#!/usr/bin/env python3
import os
import json
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import librosa.display
# pyrefly: ignore [missing-import]
import soundfile as sf
from model import BirdSoundCNN
from preprocess import compute_mel_spectrogram

# Set up page config
st.set_page_config(
    page_title="Biodiversity Sound Monitor",
    page_icon="🦜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark-themed modern layout CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Gradient */
    .title-container {
        padding: 1.5rem 0rem;
        margin-bottom: 1rem;
    }
    
    .gradient-title {
        background: linear-gradient(135deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin: 0;
    }
    
    .subtitle {
        color: #a0aec0;
        font-size: 1.1rem;
        font-weight: 300;
        margin-top: 0.2rem;
    }
    
    /* Glassmorphic Cards */
    .metric-card {
        background-color: #1a202c;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #4a5568;
    }
    
    /* Custom Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 700;
        border-radius: 6px;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .badge-aves { background-color: #2b6cb0; color: white; }
    .badge-insecta { background-color: #dd6b20; color: white; }
    .badge-amphibia { background-color: #38a169; color: white; }
    .badge-reptilia { background-color: #d69e2e; color: white; }
    .badge-unknown { background-color: #4a5568; color: white; }
    
    .species-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }
    
    .species-scientific {
        font-style: italic;
        color: #cbd5e0;
        font-size: 0.95rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions and caching
@st.cache_resource
def get_project_settings():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path_file = os.path.join(project_dir, "data", "dataset_path.txt")
    dataset_path = None
    
    if os.path.exists(dataset_path_file):
        with open(dataset_path_file, "r") as f:
            dataset_path = f.read().strip()
            
    # Check if dataset path exists and is populated
    has_dataset = False
    if dataset_path and os.path.exists(dataset_path):
        has_dataset = len(os.listdir(dataset_path)) > 0
        
    return project_dir, dataset_path, has_dataset

@st.cache_data
def load_mappings(project_dir, dataset_path, has_dataset):
    idx_to_label = {}
    taxonomy_dict = {}
    
    # Load class mapping
    mapping_path = os.path.join(project_dir, "data", "class_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r") as f:
            label_to_idx = json.load(f)
        idx_to_label = {v: k for k, v in label_to_idx.items()}
    else:
        # Dummy fallbacks for synthetic model indices
        idx_to_label = {i: f"class_{i}" for i in range(26)}
        
    # Load taxonomy.csv metadata
    taxonomy_csv = None
    if dataset_path:
        taxonomy_csv = os.path.join(dataset_path, "taxonomy.csv")
    if not taxonomy_csv or not os.path.exists(taxonomy_csv):
        taxonomy_csv = os.path.expanduser("~/.cache/kagglehub/competitions/birdclef-2026/taxonomy.csv")
        
    if os.path.exists(taxonomy_csv):
        try:
            tax_df = pd.read_csv(taxonomy_csv)
            tax_df['primary_label'] = tax_df['primary_label'].astype(str)
            for _, row in tax_df.iterrows():
                taxonomy_dict[row['primary_label']] = {
                    'scientific_name': row['scientific_name'],
                    'common_name': row['common_name'],
                    'class_name': row['class_name']
                }
        except Exception as e:
            st.sidebar.error(f"Error reading taxonomy: {e}")
                
    return idx_to_label, taxonomy_dict

@st.cache_resource
def load_classification_model(project_dir, num_classes):
    model_path = os.path.join(project_dir, "models", "verified_model.pth")
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    actual_classes = num_classes
    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location=device)
            if 'frame_classifier.weight' in state_dict:
                checkpoint_classes = state_dict['frame_classifier.weight'].shape[0]
                if checkpoint_classes != num_classes:
                    actual_classes = checkpoint_classes
            model = BirdSoundCNN(num_classes=actual_classes)
            model.load_state_dict(state_dict)
        except Exception as e:
            st.error(f"Failed to load model weights: {e}")
            model = BirdSoundCNN(num_classes=num_classes)
    else:
        model = BirdSoundCNN(num_classes=num_classes)
            
    model.to(device)
    model.eval()
    return model, device, actual_classes

@st.cache_data
def load_sample_dataset_options(dataset_path):
    train_csv = os.path.join(dataset_path, "train.csv")
    if os.path.exists(train_csv):
        try:
            df = pd.read_csv(train_csv)
            # Take a small unique sample list for demonstration dropdown (e.g. 15 classes)
            samples = df.drop_duplicates(subset=['primary_label']).head(15).reset_index(drop=True)
            return samples
        except Exception as e:
            return None
    return None

def main():
    project_dir, dataset_path, has_dataset = get_project_settings()
    
    # Header Area
    st.markdown("""
    <div class="title-container">
        <h1 class="gradient-title">🦜 Biodiversity Sound Monitor</h1>
        <p class="subtitle">Real-time acoustic analysis of birds, insects, amphibians, and reptiles using deep learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load Mapping
    idx_to_label, taxonomy_dict = load_mappings(project_dir, dataset_path, has_dataset)
    num_classes = len(idx_to_label) if idx_to_label else 26
    
    # Load Model
    model, device, loaded_classes = load_classification_model(project_dir, num_classes)
    
    # Sidebar Info
    st.sidebar.markdown("### ⚙️ System settings")
    st.sidebar.markdown(f"**Compute Device:** `{device.type.upper()}`")
    st.sidebar.markdown(f"**Loaded Model Classes:** `{loaded_classes}`")
    
    # Filter Confidence Threshold
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.20,
        step=0.05,
        help="Minimum confidence required to classify/detect a species."
    )
    
    # Choose Upload Mode
    st.markdown("### 📁 Select Sound File to Analyze")
    
    sample_df = None
    if has_dataset:
        sample_df = load_sample_dataset_options(dataset_path)
        
    mode = st.radio(
        "Acoustic Source",
        ["Select a Real Sample from Dataset", "Upload Custom Audio File"],
        horizontal=True
    )
    
    selected_audio_path = None
    true_label_info = None
    
    if mode == "Select a Real Sample from Dataset" and has_dataset and sample_df is not None:
        # Create user-friendly label descriptions
        options = []
        for _, row in sample_df.iterrows():
            lbl = str(row['primary_label'])
            info = taxonomy_dict.get(lbl, {})
            common = info.get('common_name', f"Index {lbl}")
            scientific = info.get('scientific_name', "")
            options.append({
                'label': f"{common} ({scientific})" if scientific else common,
                'filename': row['filename'],
                'primary_label': lbl
            })
            
        selected_option = st.selectbox(
            "Choose species audio clip:",
            options,
            format_func=lambda x: x['label']
        )
        
        if selected_option:
            selected_audio_path = os.path.join(dataset_path, "train_audio", selected_option['filename'])
            true_label_info = taxonomy_dict.get(selected_option['primary_label'])
            
    else:
        uploaded_file = st.file_uploader(
            "Upload an audio file (.ogg, .wav, .mp3):",
            type=["ogg", "wav", "mp3"]
        )
        if uploaded_file:
            # Save uploaded file to temp path
            temp_path = os.path.join(project_dir, "temp_test_data", "uploaded_sample.dat")
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            selected_audio_path = temp_path
            
    # Process if file is loaded
    if selected_audio_path and os.path.exists(selected_audio_path):
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 🎧 Listen")
            st.audio(selected_audio_path)
            
            if true_label_info:
                st.info(
                    f"**True Ground-Truth Class:** {true_label_info['common_name']} "
                    f"(*{true_label_info['scientific_name']}*) [{true_label_info['class_name']}]"
                )
                
        # Analysis Actions
        if st.button("🔍 Run Audio Tagging Analysis", type="primary"):
            with st.spinner("Computing Mel-Spectrogram and running model inference..."):
                # 1. Preprocess audio
                melspec = compute_mel_spectrogram(selected_audio_path)
                
                if melspec is not None:
                    # 2. Render Spectrogram Plot
                    with col2:
                        st.markdown("#### 📊 Log-Mel Spectrogram")
                        fig, ax = plt.subplots(figsize=(8, 3.5))
                        # Dark plot style
                        fig.patch.set_facecolor('#1a202c')
                        ax.set_facecolor('#1a202c')
                        ax.tick_params(colors='white')
                        ax.xaxis.label.set_color('white')
                        ax.yaxis.label.set_color('white')
                        ax.title.set_color('white')
                        
                        img = librosa.display.specshow(
                            melspec, sr=32000, hop_length=512, 
                            x_axis='time', y_axis='mel', ax=ax, cmap='magma'
                        )
                        ax.set_title("Spectral Signature")
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                        
                    # 3. Model Inference
                    spec_tensor = torch.tensor(melspec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    with torch.no_grad():
                        clip_logits, _ = model(spec_tensor)
                        probabilities = torch.sigmoid(clip_logits)[0].cpu().numpy()
                        
                    # 4. Filter Predictions
                    preds = []
                    for idx, prob in enumerate(probabilities):
                        if prob >= confidence_threshold:
                            label = idx_to_label.get(idx, f"index_{idx}")
                            tax_info = taxonomy_dict.get(label, {
                                'common_name': f"Unknown Species ({label})",
                                'scientific_name': "N/A",
                                'class_name': "Unknown"
                            })
                            preds.append({
                                'label': label,
                                'common_name': tax_info['common_name'],
                                'scientific_name': tax_info['scientific_name'],
                                'class_name': tax_info['class_name'],
                                'prob': float(prob)
                            })
                            
                    # Sort by probability descending
                    preds = sorted(preds, key=lambda x: x['prob'], reverse=True)
                    
                    # Display Predictions
                    st.markdown("### 🏆 Species Detections")
                    
                    # Check if the highest probability class is noise/ambient sound
                    top_idx = np.argmax(probabilities)
                    top_label_key = idx_to_label.get(top_idx, f"index_{top_idx}")
                    top_prob = probabilities[top_idx]
                    
                    # Check common name or label key for noise terms
                    tax_info_top = taxonomy_dict.get(top_label_key, {})
                    common_name_top = tax_info_top.get('common_name', top_label_key).lower()
                    
                    is_noise_type = any(term in top_label_key.lower() or term in common_name_top for term in ["noise", "bg", "ambient", "static", "background", "silence"])
                    
                    if is_noise_type and top_prob >= confidence_threshold:
                        st.info(
                            f"🚨 **Background Noise Detected:** The model classified this audio primarily as "
                            f"**Ambient/Background Noise** (Confidence: `{top_prob*100:.1f}%`). "
                            f"No bird vocalizations were recognized."
                        )
                    elif len(preds) == 0:
                        st.warning(
                            f"⚠️ **Non-Bird/Ambient Audio:** No bird species were detected above the confidence threshold of {confidence_threshold:.2f}. "
                            f"This recording likely consists entirely of background noise, wind, rain, static, or silence."
                        )
                        # Show top predictions
                        st.markdown("#### Top alternative guesses:")
                        top_indices = np.argsort(probabilities)[::-1][:3]
                        for rank, idx in enumerate(top_indices):
                            label = idx_to_label.get(idx, f"index_{idx}")
                            tax_info = taxonomy_dict.get(label, {
                                'common_name': f"Unknown Species ({label})",
                                'scientific_name': "N/A",
                                'class_name': "Unknown"
                             })
                            st.write(
                                f"*{rank+1}.* **{tax_info['common_name']}** — Confidence: `{probabilities[idx]*100:.1f}%`"
                            )
                    else:
                        # Draw cards for detected species
                        for p in preds:
                            # Map class tag to badge style
                            class_tag = p['class_name'].lower()
                            badge_style = f"badge-{class_tag}" if class_tag in ['aves', 'insecta', 'amphibia', 'reptilia'] else "badge-unknown"
                            
                            st.markdown(f"""
                            <div class="metric-card">
                                <span class="badge {badge_style}">{p['class_name']}</span>
                                <div class="species-title">{p['common_name']}</div>
                                <div class="species-scientific">{p['scientific_name']}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.progress(p['prob'])
                            st.write(f"**Confidence:** `{p['prob']*100:.1f}%`")
                else:
                    st.error("Failed to load and preprocess audio file. Make sure it is a valid audio format.")
                    
    elif not has_dataset:
        st.warning("Competition dataset directory not found locally. Visualizing sample selections from disk is disabled, but you can still upload your own audio files!")
        
if __name__ == "__main__":
    main()

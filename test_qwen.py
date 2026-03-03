import os
import torch
import json
import re
from transformers import (
    AutoProcessor, 
    AutoModelForImageTextToText, 
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    AutoModelForSeq2SeqLM
)
from qwen_vl_utils import process_vision_info
import pandas as pd
import time
import gc
import cv2
from PIL import Image
import numpy as np

### KONFIGURACJA

models_to_test = [
    # QWEN 2.5VL
    {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "friendly_name": "Qwen2.5-VL-7B-Instruct",
        "quantization": None
    },
    { # WAŻNY DO TESTU
        "model_id": "Qwen/Qwen2.5-VL-32B-Instruct-AWQ",
        "friendly_name": "Qwen2.5-VL-32B-Instruct-AWQ",
        "quantization": None
    },
    # QWEN 3VL
    {
        "model_id": "Qwen/Qwen3-VL-4B-Instruct",
        "friendly_name": "Qwen3-VL-4B-Instruct",
        "quantization": None
    },
    { # WAŻNY DO TESTU
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "friendly_name": "Qwen3-VL-8B-Instruct",
        "quantization": None
    },
    { # WAŻNY DO TESTU
        "model_id": "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8", # PRAWDOPODOBNIE ZA DUŻY NA 32GB VRAM
        "friendly_name": "Qwen3-VL-30B-A3B-Instruct-FP8",
        "quantization": None
    },
    # QWEN 3.5
    {
        "model_id": "Qwen/Qwen3.5-9B",
        "friendly_name": "Qwen35-9B",
        "quantization": None
    },
    {
        "model_id": "Qwen/Qwen3.5-27B-FP8",
        "friendly_name": "Qwen35-27B-FP8",
        "quantization": None
    },
    {
        "model_id": "Qwen/Qwen3.5-2B",
        "friendly_name": "Qwen35-2B",
        "quantization": None
    },
    # QWEN-BASED
    { # WAŻNY DO TESTU
        "model_id": "TencentARC/DSR_Suite-Model",
        "friendly_name": "TencentARC-DSR-Suite",
        "quantization": None
    },
    # Mistral
    { # WAŻNY DO TESTU
        "model_id": "unsloth/Ministral-3-14B-Instruct-2512",
        "friendly_name": "Ministral-3-14B-Instruct-2512",
        "quantization": None
    },
    {
        "model_id": "unsloth/Ministral-3-8B-Instruct-2512",
        "friendly_name": "Ministral-3-8B-Instruct-2512",
        "quantization": None 
    },
    # LLaVA
    { # WAŻNY DO TESTU - ale pewnie nie zwróci JSONa
        "model_id": "byminji/LLaVA-NeXT-13B-Video-FT",
        "friendly_name": "LLaVA-NeXT-13B-Video-FT",
        "quantization": None
    },
    {
        "model_id": "byminji/LLaVA-NeXT-7B-Video-FT",
        "friendly_name": "LLaVA-NeXT-7B-Video-FT",
        "quantization": None
    }
]

fps_options = [1.0, 3.0, 5.0, 10.0]
resolution = (1024, 576) # Little lower resolution than original 1280x720
video_path = "DATASET\\little_videos"
max_generation_time_sec = 30 # Videos are 3s long, so 10x time should be enough

video_system_prompt = (
    "You are an expert AI video surveillance and security analyzer. "
    "Your job is to determine if there is a major security incident or anomaly in the video. "
    "You should not report minor anomalies or normal activities. Focus only on significant events that could indicate a security threat."
    "Your task is to analyze the video and output the result EXCLUSIVELY as a valid JSON object. "
    "Do not include any conversational text, markdown formatting, or explanations outside the JSON. "
    "Use the exact following structure:\n"
    "{\n"
    '  "is_incident": boolean,\n'
    '  "threat_classification": "string"\n'
    '  "description": "string",\n'
    "}"
)

video_user_prompt = (
    "Analyze the provided video for any security incidents or unusual activities. "
    "Populate the JSON fields as follows:\n"
    "1. 'is_incident': true if there is an incident or anomaly, false if everything is normal.\n"
    "2. 'threat_classification': a short classification of the threat (e.g., 'Explosion', 'Fire', 'Intrusion', 'Violence', 'Collison' or other).\n"
    "3. 'description': a concise general description of the main events in the video.\n"
)

frames_system_prompt = (
    "You are an expert AI video surveillance and security analyzer. "
    "Your job is to determine if there is a major security incident or anomaly in the video (represented by multiple frames). "
    "You should not report minor anomalies or normal activities. Focus only on significant events that could indicate a security threat."
    "Your task is to analyze the video and output the result EXCLUSIVELY as a valid JSON object. "
    "Do not include any conversational text, markdown formatting, or explanations outside the JSON. "
    "Use the exact following structure:\n"
    "{\n"
    '  "is_incident": boolean,\n'
    '  "threat_classification": "string"\n'
    '  "description": "string",\n'
    "}"
)

frames_user_prompt = (
    "Analyze the provided video (multiple frames) for any security incidents or unusual activities. "
    "Populate the JSON fields as follows:\n"
    "1. 'is_incident': true if there is an incident or anomaly, false if everything is normal.\n"
    "2. 'threat_classification': a short classification of the threat (e.g., 'Explosion', 'Fire', 'Intrusion', 'Violence', 'Collison' or other).\n"
    "3. 'description': a concise general description of the main events in the video.\n"
)

### KOD

class TimeoutStoppingCriteria(StoppingCriteria):
    def __init__(self, max_time_seconds):
        self.start_time = time.time()
        self.max_time_seconds = max_time_seconds

    def __call__(self, input_ids, scores, **kwargs):
        if time.time() - self.start_time > self.max_time_seconds:
            print("\n=== PRZERWANIE GENEROWANIA: PRZEKROCZONO LIMIT CZASU ===")
            return True
        return False

def extract_frames(video_path, target_fps=1.0):
    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps == 0:
        original_fps = 30.0
        
    frame_interval = max(1, int(original_fps / target_fps))
    frames = []
    count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            # OpenCV czyta w BGR, zamieniamy na RGB i PIL Image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        count += 1
        
    cap.release()
    return frames

all_videos = [f for f in os.listdir(video_path) if f.endswith(".mp4")]

for model_info in models_to_test:
    model_id = model_info["model_id"]
    quantization = model_info["quantization"]
    friendly_name = f"{model_info['friendly_name']}_{quantization if quantization else 'no_quant'}"
    output_csv = f"results_{friendly_name}.csv"

    print(f"\n=== TESTOWANIE MODEL: {friendly_name} ===")
    if quantization == "8bit":
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True
        )
    elif quantization == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None

    processor = AutoProcessor.from_pretrained(model_id)

    model_class = AutoModelForImageTextToText
    if quantization_config:
        model = model_class.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map="auto",
            #attn_implementation="flash_attention_2" 
            # Powyższa linia wymaga na linux wywołania:
            # pip install ninja
            # pip install flash-attn --no-build-isolation
            # Nie jest to koniecznie wymagane, ale może zwiększyć wydajność
        )
    else:
        model = model_class.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            #attn_implementation="flash_attention_2"
            # JW
        )
    torch.cuda.empty_cache()
    for video_file in all_videos:
        for fps in fps_options:
            print(f"\nTestowanie modelu {model_id}/q_{quantization} na video {video_file} z FPS={fps}")

            input_video = os.path.join(video_path, video_file)
            if "qwen" in model_id.lower() or "tencent" in model_id.lower():
                messages = [
                    {"role": "system", "content": video_system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": input_video, "max_pixels": resolution[0] * resolution[1], "fps": fps},
                            {"type": "text", "text": video_user_prompt},
                        ],
                    }
                ]

                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

            elif "llava" in model_id.lower():
                video_frames_pil = extract_frames(input_video, target_fps=fps)
                
                clip = [np.array(frame) for frame in video_frames_pil]
                
                messages = [
                    {"role": "system", "content": video_system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video"},
                            {"type": "text", "text": video_user_prompt},
                        ],
                    },
                ]
                
                text = processor.apply_chat_template(messages, add_generation_prompt=True)
                
                inputs = processor(
                    text=[text],
                    videos=[clip], 
                    padding=True,
                    return_tensors="pt"
                ).to(model.device)

            else:
                video_frames = extract_frames(input_video, target_fps=fps)
                
                content_list = []
                content_list.append({
                    "type": "text", 
                    "text": "Below are sequential frames extracted from a surveillance video in chronological order:\n"
                })

                for i, frame in enumerate(video_frames):
                    content_list.append({"type": "text", "text": f"Frame {i+1}: "})
                    content_list.append({"type": "image"})
                    content_list.append({"type": "text", "text": "\n"})

                content_list.append({"type": "text", "text": frames_user_prompt})

                messages = [
                    {"role": "system", "content": frames_system_prompt},
                    {"role": "user", "content": content_list}
                ]

                if hasattr(processor, 'apply_chat_template'):
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                else:
                    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                
                inputs = processor(
                    text=[text],
                    images=video_frames,
                    padding=True,
                    return_tensors="pt"
                ).to(model.device)

            input_token_count = inputs.input_ids.shape[1]
            start_time = time.time()

            stopping_criteria = StoppingCriteriaList([TimeoutStoppingCriteria(max_generation_time_sec)])
            
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=512#,
                    #stopping_criteria=stopping_criteria
                )

            end_time = time.time()
            generation_time = round(end_time - start_time, 2)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_tokens_count = len(generated_ids_trimmed[0])

            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            full_response = output_text[0]

            # print("\n=== SUROWA ODPOWIEDŹ MODELU ===")
            # print(full_response)

            row = {
                "model_id": model_id,
                "video_file": video_file,
                "fps": fps,
                "resolution": resolution,
                "input_tokens": input_token_count,
                "output_tokens": output_tokens_count,
                "response_time_sec": generation_time
            }

            print("\n=== SPARSOWANY WYNIK W PYTHONIE ===")
            try:
                # Bezpieczne wyciąganie JSON-a z tekstu (od { do })
                json_match = re.search(r'\{.*\}', full_response, re.DOTALL)
                
                if json_match:
                    # Zamiana tekstu na słownik (dictionary) Pythona
                    data = json.loads(json_match.group()) 
                    
                    print(f"Czy jest incydent?    {'TAK' if data.get('is_incident') else 'NIE'}")
                    print(f"Klasyfikacja:         {data.get('threat_classification')}")
                    print(f"Opis sytuacji:        {data.get('description')}")

                    row.update({
                        "is_incident": data.get("is_incident", "N/A"),
                        "threat_classification": data.get("threat_classification", "N/A"),
                        "description": data.get("description", "N/A")
                    })
                else:
                    print("Nie udało się znaleźć formatu JSON w odpowiedzi.")
                    if generation_time >= max_generation_time_sec:
                        row.update({
                            "is_incident": "TIMEOUT",
                            "threat_classification": "TIMEOUT",
                            "description": "TIMEOUT"
                        })
                    else:
                        row.update({
                            "is_incident": "NOT_JSON",
                            "threat_classification": "NOT_JSON",
                            "description": full_response.replace("\n", " ")
                        })
                    
            except Exception as e:
                print(f"Błąd parsowania: {e}")
                row.update({
                    "is_incident": "ERROR",
                    "threat_classification": "ERROR",
                    "description": "ERROR"
                })

            df_row = pd.DataFrame([row])
            if not os.path.isfile(output_csv):
                df_row.to_csv(output_csv, index=False, encoding='utf-8-sig')
            else:
                df_row.to_csv(output_csv, mode='a', header=False, index=False, encoding='utf-8-sig')
    
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(10)
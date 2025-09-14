import os
import json
import random
import datetime
from tqdm import tqdm
import google.generativeai as genai

# --- 1. CONFIGURATION ---

# IMPORTANT: Set your Google API Key.
# It's best practice to set this as an environment variable.
# If not, you can uncomment the line below and paste your key directly.
# os.environ['GOOGLE_API_KEY'] = "YOUR_API_KEY_HERE"
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

# Configuration for the dataset generation
NUM_EXAMPLES_TO_GENERATE = 100 # Change this to create more examples (e.g., 500)
OUTPUT_FILE_NAME = "dataset.jsonl"
OUTPUT_DIR = "data"
MODEL_NAME = "gemini-2.5-flash"

# Pool of realistic subjects to generate schedules from
SUBJECT_POOL = [
    "Calculus I", "Linear Algebra", "Organic Chemistry", "Physics (Mechanics)",
    "Data Structures & Algorithms", "World History 1900-2000", "Introduction to Psychology",
    "Microeconomics", "Cell Biology", "English Literature", "Computer Networks",
    "Database Systems", "Thermodynamics", "Art History", "Political Science"
]

# --- 2. HELPER FUNCTIONS ---

def generate_random_schedule():
    """Generates a random exam schedule as a formatted string."""
    num_exams = random.randint(2, 5)
    selected_subjects = random.sample(SUBJECT_POOL, num_exams)
    
    start_date = datetime.date.today() + datetime.timedelta(days=7) # Exams start next week
    schedule_lines = ["Exam Schedule:"]
    
    for subject in selected_subjects:
        exam_date = start_date + datetime.timedelta(days=random.randint(0, 21))
        schedule_lines.append(f"- {subject}: {exam_date.strftime('%Y-%m-%d')}")
        
    return "\n".join(schedule_lines)

def _extract_text_from_response(response):
    """Try several common response shapes to get the text content."""
    # genai.generate -> response.output[0].content[0].text in many clients
    try:
        return response.output[0].content[0].text
    except Exception:
        pass
    # fallback attributes
    if hasattr(response, "text"):
        return response.text
    if hasattr(response, "output_text"):
        return response.output_text
    # dict-like fallback
    try:
        if isinstance(response, dict):
            # deep search for a string
            def walk(obj):
                if isinstance(obj, str):
                    return obj
                if isinstance(obj, list):
                    for item in obj:
                        r = walk(item)
                        if r:
                            return r
                if isinstance(obj, dict):
                    for v in obj.values():
                        r = walk(v)
                        if r:
                            return r
                return None
            return walk(response)
    except Exception:
        pass
    return None

def generate_study_plan_json(schedule_str, model_name):
    """Uses a powerful LLM to generate a high-quality JSON study plan."""
    
    # This is the detailed prompt that teaches the LLM how to behave
    prompt = f"""
You are a data generator. Your sole purpose is to create a perfectly formatted JSON object representing a study plan.

**Instructions:**
1.  Analyze the provided exam schedule.
2.  Create a logical study plan with 1-2 study sessions per day.
3.  Each session should be 1-2 hours long.
4.  Do not schedule any sessions after 10 PM.
5.  The output MUST be a single JSON object and nothing else. Do not include any text before or after the JSON.
6.  The JSON must follow this exact schema:
    {{
      "study_plan": [
        {{
          "date": "YYYY-MM-DD",
          "sessions": [
            {{
              "start_time": "HH:MM",
              "end_time": "HH:MM",
              "subject": "Subject Name",
              "topic": "A brief, specific topic to cover"
            }}
          ]
        }}
      ]
    }}

**Input Exam Schedule:**
---
{schedule_str}
---

Now, generate the JSON study plan.
"""
    response = None
    try:
        # Use the top-level generate call; pass the model name
        response = genai.generate(model=model_name, prompt=prompt)
        text = _extract_text_from_response(response)
        if not text:
            raise ValueError("No text found in model response.")
        # Clean up common code block markers
        json_text = text.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(json_text)
    except (json.JSONDecodeError, ValueError, Exception) as e:
        print(f"Error generating or parsing JSON: {e}")
        if response is not None:
            try:
                print(f"LLM produced this output: {_extract_text_from_response(response)}")
            except Exception:
                print("LLM produced an unprintable response object.")
        return None

# --- 3. MAIN SCRIPT ---

if __name__ == "__main__":
    if not os.environ.get("GOOGLE_API_KEY"):
        print("🔴 ERROR: GOOGLE_API_KEY environment variable not set.")
        exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE_NAME)

    print(f"🤖 Starting dataset generation for {NUM_EXAMPLES_TO_GENERATE} examples...")
    
    # Use the model name directly with genai.generate
    generation_model_name = MODEL_NAME
    
    with open(output_path, "w", encoding="utf-8") as f:
        for _ in tqdm(range(NUM_EXAMPLES_TO_GENERATE)):
            # Step A: Generate a realistic input
            random_schedule = generate_random_schedule()
            
            # Step B: Use the powerful LLM to generate the high-quality output
            study_plan = generate_study_plan_json(random_schedule, generation_model_name)
            
            # Step C: If generation was successful, format and save the example
            if study_plan:
                # This is the modern "messages" format for fine-tuning
                user_content = f"As an expert study planner, create a JSON study plan for the following schedule:\n{random_schedule}"
                
                # The assistant's content is the clean JSON string
                assistant_content = json.dumps(study_plan, indent=2)
                
                # Create the final JSON object for the line in the .jsonl file
                training_example = {
                    "messages": [
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content}
                    ]
                }
                
                # Write the JSON object as a single line in the output file
                f.write(json.dumps(training_example, ensure_ascii=False) + "\n")

    print(f"\n✅ Success! Dataset saved to '{output_path}'.")
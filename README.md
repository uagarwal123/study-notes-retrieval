The goal of this project is to create a retreival based system grounded in my personal study notes. I want to ensure that the answers reflect course specific defintions rather than general internet sources. 

My system will take a natural language query and using TF-IDF vectorization of my study notes, identify the most relevant lecture to answer the query, pass it to a local LLM which will be instructed through a system prompt to only generate a small summary of the retrieved content. My motivation here is that often times ive noticed professors prefer answers as stated in the lectures over general defintions found over the internet. As I have quite a bit of notes, I want to speed up the process of identifying which lecture contains the answer to my question.

As an extension, I would also like to make this accessible using the command line interface.

## Setup & Running
 
**1. Install dependencies**
```bash
pip install -r requirements.txt
```
 
**2. Download the spaCy language model**
```bash
python -m spacy download en_core_web_sm
```
 
**3. Create a `.env` file in the project root with your Groq API key (get one at https://console.groq.com/keys)**
```
GROQ_API_KEY="your_groq_api_key_here"
```
 
**4. Run the terminal version**
```bash
python main.py
```
 
**Or run the Streamlit interface**
```bash
streamlit run interface.py
```
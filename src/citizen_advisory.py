"""
Citizen Health Risk Advisory Agent.

Generates ward-level health advisories in English, Tamil and Kannada based
on the forecast AQI category. In production, the generation step would use
an LLM to compose fully natural, ward-specific language (mentioning
nearby schools/hospitals, local landmarks, etc.); this prototype uses a
templated approach so the full pipeline runs deterministically offline,
with the LLM integration point clearly marked below.
"""
import json

TEMPLATES = {
    "English": {
        "Good":         "Air quality is good today. Enjoy normal outdoor activity.",
        "Satisfactory": "Air quality is satisfactory. Sensitive individuals may notice minor discomfort during prolonged outdoor exertion.",
        "Moderate":     "Air quality is moderate. People with asthma, lung or heart disease, children and the elderly should reduce prolonged outdoor exertion.",
        "Poor":         "Air quality is poor. Avoid prolonged outdoor exertion, especially near main roads. Sensitive groups should stay indoors where possible.",
        "Very Poor":    "Air quality is very poor. Everyone should reduce outdoor activity. Sensitive groups should avoid going outdoors and use a mask (N95) if going out is unavoidable.",
        "Severe":       "Air quality is severe -- a health emergency for sensitive groups and a risk for everyone. Avoid all outdoor activity. Keep windows closed and use an air purifier indoors if available.",
    },
    "Tamil": {
        "Good":         "இன்று காற்றின் தரம் நல்லதாக உள்ளது. வெளியில் இயல்பாக செயல்படலாம்.",
        "Satisfactory": "காற்றின் தரம் திருப்திகரமாக உள்ளது. நீண்ட நேரம் வெளியில் உழைப்பவர்கள் சிறிது சிரமத்தை உணரலாம்.",
        "Moderate":     "காற்றின் தரம் நடுத்தரமாக உள்ளது. ஆஸ்துமா, இதய நோய் உள்ளவர்கள், குழந்தைகள் மற்றும் முதியோர் நீண்ட நேர வெளிப்புற உழைப்பைக் குறைக்க வேண்டும்.",
        "Poor":         "காற்றின் தரம் மோசமாக உள்ளது. முக்கிய சாலைகளுக்கு அருகில் நீண்ட நேரம் வெளியில் இருப்பதைத் தவிர்க்கவும்.",
        "Very Poor":    "காற்றின் தரம் மிக மோசமாக உள்ளது. அனைவரும் வெளிப்புற செயல்பாட்டைக் குறைக்க வேண்டும். வெளியே செல்பவர்கள் N95 மாஸ்க் அணியவும்.",
        "Severe":       "காற்றின் தரம் கடுமையானது -- இது ஒரு சுகாதார அவசரநிலை. வெளிப்புற செயல்பாடுகளை முற்றிலும் தவிர்க்கவும். ஜன்னல்களை மூடி வைக்கவும்.",
    },
    "Kannada": {
        "Good":         "ಇಂದು ಗಾಳಿಯ ಗುಣಮಟ್ಟ ಉತ್ತಮವಾಗಿದೆ. ಸಾಮಾನ್ಯ ಹೊರಾಂಗಣ ಚಟುವಟಿಕೆಯನ್ನು ಆನಂದಿಸಿ.",
        "Satisfactory": "ಗಾಳಿಯ ಗುಣಮಟ್ಟ ತೃಪ್ತಿಕರವಾಗಿದೆ. ದೀರ್ಘಕಾಲ ಹೊರಾಂಗಣ ಶ್ರಮ ಮಾಡುವವರು ಸ್ವಲ್ಪ ಅಸ್ವಸ್ಥತೆ ಅನುಭವಿಸಬಹುದು.",
        "Moderate":     "ಗಾಳಿಯ ಗುಣಮಟ್ಟ ಮಧ್ಯಮವಾಗಿದೆ. ಆಸ್ತಮಾ, ಹೃದಯ ಕಾಯಿಲೆ ಇರುವವರು, ಮಕ್ಕಳು ಮತ್ತು ಹಿರಿಯರು ದೀರ್ಘಕಾಲ ಹೊರಾಂಗಣ ಶ್ರಮ ಕಡಿಮೆ ಮಾಡಬೇಕು.",
        "Poor":         "ಗಾಳಿಯ ಗುಣಮಟ್ಟ ಕಳಪೆಯಾಗಿದೆ. ಮುಖ್ಯ ರಸ್ತೆಗಳ ಬಳಿ ದೀರ್ಘಕಾಲ ಹೊರಾಂಗಣದಲ್ಲಿ ಇರುವುದನ್ನು ತಪ್ಪಿಸಿ.",
        "Very Poor":    "ಗಾಳಿಯ ಗುಣಮಟ್ಟ ತುಂಬಾ ಕಳಪೆಯಾಗಿದೆ. ಎಲ್ಲರೂ ಹೊರಾಂಗಣ ಚಟುವಟಿಕೆ ಕಡಿಮೆ ಮಾಡಿ. ಹೊರಗೆ ಹೋಗುವವರು N95 ಮಾಸ್ಕ್ ಧರಿಸಿ.",
        "Severe":       "ಗಾಳಿಯ ಗುಣಮಟ್ಟ ತೀವ್ರವಾಗಿದೆ -- ಇದು ಆರೋಗ್ಯ ತುರ್ತುಸ್ಥಿತಿ. ಎಲ್ಲಾ ಹೊರಾಂಗಣ ಚಟುವಟಿಕೆಗಳನ್ನು ತಪ್ಪಿಸಿ. ಕಿಟಕಿಗಳನ್ನು ಮುಚ್ಚಿ.",
    },
}

# --- LLM INTEGRATION POINT ---
# In production, replace `TEMPLATES[lang][category]` below with a call to
# an LLM (e.g. Claude) prompted with the ward name, category, nearby
# vulnerable-population landmarks and target language, to generate a
# fully natural, ward-specific advisory. Kept templated here so the
# prototype runs fully offline without an API key.


def generate_advisories():
    worklist = json.load(open("/home/claude/atmosai/data/enforcement_worklist.json"))
    advisories = []
    for w in worklist:
        category = w["aqi_category"]
        advisories.append({
            "ward_id": w["ward_id"],
            "ward_name": w["ward_name"],
            "aqi_category": category,
            "messages": {lang: TEMPLATES[lang][category] for lang in TEMPLATES},
        })
    with open("/home/claude/atmosai/data/citizen_advisories.json", "w") as f:
        json.dump(advisories, f, indent=2, ensure_ascii=False)
    print(json.dumps(advisories, indent=2, ensure_ascii=False))
    print("\nSaved -> data/citizen_advisories.json")
    return advisories


if __name__ == "__main__":
    generate_advisories()

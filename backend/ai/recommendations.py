import os
import json
import logging
import traceback
import urllib.request
import urllib.error

logger = logging.getLogger(__name__)

def get_deterministic_triggers(overall_risk, max_risk_components):
    """
    Evaluates analysis data to determine safety triggers based on deterministic rules.
    """
    triggers = []
    
    if max_risk_components.get("wetness", 0) > 70:
        triggers.append({"action": "Change to Wet Tyres", "source": "wetness", "severity": "High"})
    elif max_risk_components.get("wetness", 0) > 40:
        triggers.append({"action": "Use Intermediate Tyres", "source": "wetness", "severity": "Medium"})
        
    if max_risk_components.get("cracks", 0) > 60:
        triggers.append({"action": "Avoid Outer Racing Line", "source": "cracks", "severity": "High"})
    elif max_risk_components.get("cracks", 0) > 30:
        triggers.append({"action": "Monitor Surface Degradation", "source": "cracks", "severity": "Low"})
        
    if max_risk_components.get("roadDamage", 0) > 0:
        triggers.append({"action": "Evade Pothole/Damage", "source": "roadDamage", "severity": "Critical"})
        
    if overall_risk > 75:
        triggers.append({"action": "Track Unsafe - Consider Red Flag", "source": "risk", "severity": "Critical"})
    elif len(triggers) == 0 and overall_risk < 20:
        triggers.append({"action": "Continue Monitoring", "source": "risk", "severity": "Low"})
        
    return triggers

def get_fallback_recommendations(triggers):
    """Fallback if Groq API fails."""
    recommendations = []
    for t in triggers:
        recommendations.append({
            "action": t["action"],
            "reason": f"System determined {t['source']} condition requires this action.",
            "severity": t["severity"],
            "timestamp": 0.0,
            "source": t["source"]
        })
    return recommendations

def call_groq_api(messages):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")
        
    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    data = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": 0.2
    }
    
    try:
        req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        logger.error(f"Groq HTTP {e.code}: {body}")
        raise

def generate_recommendations(overall_risk, max_risk_components):
    """
    Generates intelligent, explainable recommendations based on verified structured evidence using Groq.
    """
    triggers = get_deterministic_triggers(overall_risk, max_risk_components)
    
    if not triggers:
        return get_fallback_recommendations([{"action": "Continue Monitoring", "source": "risk", "severity": "Low"}])
    
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        logger.warning("GROQ_API_KEY not found. Using deterministic fallback recommendations.")
        return get_fallback_recommendations(triggers)
        
    recommendations = []
    
    prompt = f"""
    You are a professional racing-team track engineer.
    Explain the following track safety recommendations concisely.
    Do not invent new hazards, detections, or timestamps. Use ONLY the provided evidence.
    
    Evidence:
    - Overall Risk: {overall_risk}/100
    - Triggering Conditions: {json.dumps(max_risk_components)}
    - Required Actions: {json.dumps(triggers)}
    
    Output a valid JSON object containing a 'recommendations' array. Each item MUST have:
    "action" (string), "reason" (string, your professional explanation), "severity" (string), "timestamp" (float, always 0.0), and "source" (string).
    """
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        response_text = call_groq_api(messages)
        parsed_response = json.loads(response_text)
        
        if "recommendations" in parsed_response and isinstance(parsed_response["recommendations"], list):
            recommendations = parsed_response["recommendations"]
        else:
            raise ValueError("Missing 'recommendations' array in JSON")
            
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return get_fallback_recommendations(triggers)
        
    return recommendations

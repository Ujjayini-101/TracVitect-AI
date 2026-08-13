import os
import uuid
import logging
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

logger = logging.getLogger(__name__)

def generate_charts(analysis_data, output_dir):
    """
    Generates charts for the report and saves them as images.
    Returns a dictionary of chart image paths.
    """
    chart_paths = {}
    
    # 1. Risk Over Time Chart
    timeline = analysis_data.get("timeline", [])
    if timeline:
        timestamps = [item.get("timestamp", i) for i, item in enumerate(timeline)]
        scores = [item.get("riskScore", 0) for item in timeline]
        
        plt.figure(figsize=(8, 4))
        plt.plot(timestamps, scores, marker='o', linestyle='-', color='r')
        plt.title('Risk Over Time')
        plt.xlabel('Timestamp (s)')
        plt.ylabel('Overall Risk Score')
        plt.ylim(0, 100)
        plt.grid(True)
        
        path = os.path.join(output_dir, 'risk_over_time.png')
        plt.savefig(path)
        plt.close()
        chart_paths['risk_over_time'] = path
        
    # 2. Future Lap Projected Risk
    future_laps = analysis_data.get("futureLapPrediction", [])
    if future_laps:
        laps = [str(item.get("lap", "")) for item in future_laps]
        proj_scores = [item.get("projectedRisk", 0) for item in future_laps]
        
        plt.figure(figsize=(6, 4))
        plt.bar(laps, proj_scores, color=['green' if s < 30 else 'orange' if s < 60 else 'red' for s in proj_scores])
        plt.title('Future Lap Projected Risk')
        plt.xlabel('Lap')
        plt.ylabel('Projected Risk (0-100)')
        plt.ylim(0, 100)
        plt.grid(axis='y')
        
        path = os.path.join(output_dir, 'future_lap_projection.png')
        plt.savefig(path)
        plt.close()
        chart_paths['future_lap_projection'] = path
        
    return chart_paths

def generate_report(analysis_data, output_path=None):
    """
    Generates a PDF report summarizing the analysis data.
    """
    logger.info("Generating PDF report...")
    
    os.makedirs("processed", exist_ok=True)
    if output_path is None:
        output_path = f"processed/report_{uuid.uuid4().hex}.pdf"
        
    # Generate charts
    chart_paths = generate_charts(analysis_data, "processed")
    
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = styles['Heading1']
    title_style.alignment = 1 # Center
    story.append(Paragraph("TracVitect AI Session Summary", title_style))
    story.append(Spacer(1, 12))
    
    # 0. Session Information
    session = analysis_data.get('session', {})
    if session:
        story.append(Paragraph("Session Information", styles['Heading2']))
        session_data_table = [
            ["Track", session.get("track", "---"), "Air Temp", f"{session.get('airTemp', '--')} C"],
            ["Session", session.get("sessionName", "---"), "Track Temp", f"{session.get('trackTemp', '--')} C"],
            ["Date", session.get("date", "---"), "Humidity", f"{session.get('humidity', '--')} %"],
            ["Weather", session.get("condition", "---"), "Wind", f"{session.get('wind', '--')} km/h"]
        ]
        st = Table(session_data_table, colWidths=[100, 150, 100, 150])
        st.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.whitesmoke),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey)
        ]))
        story.append(st)
        story.append(Spacer(1, 12))
    
    # 1. Summary
    story.append(Paragraph("1. Current Track Risk Score", styles['Heading2']))
    story.append(Paragraph(f"<b>Overall Risk Index:</b> {analysis_data.get('currentRiskScore', 0)} / 100", styles['Normal']))
    story.append(Spacer(1, 12))
    
    # 2. Risk Breakdown
    story.append(Paragraph("2. Risk Breakdown", styles['Heading2']))
    breakdown = analysis_data.get("riskBreakdown", {})
    data = [["Component", "Risk Score (0-100)"]]
    for k, v in breakdown.items():
        if k == "roadDamage":
            display_name = "Road Damage / Potholes"
        elif k == "wetness":
            display_name = "Wetness Risk"
        else:
            display_name = k.capitalize()
        data.append([display_name, str(v)])
        
    t = Table(data, colWidths=[200, 200])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 12),
        ('BACKGROUND', (0,1), (-1,-1), colors.beige),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))
    story.append(t)
    story.append(Spacer(1, 12))
    
    # 3. Charts
    if 'risk_over_time' in chart_paths:
        story.append(Paragraph("3. Risk Over Time", styles['Heading2']))
        story.append(Image(chart_paths['risk_over_time'], width=400, height=200))
        story.append(Spacer(1, 12))
        
    if 'future_lap_projection' in chart_paths:
        story.append(Paragraph("4. Future Lap Projected Risk", styles['Heading2']))
        story.append(Image(chart_paths['future_lap_projection'], width=300, height=200))
        story.append(Spacer(1, 12))
        
    # 4. Recommendations
    story.append(Paragraph("5. AI Recommendations", styles['Heading2']))
    recs = analysis_data.get("recommendations", [])
    if recs:
        for rec in recs:
            story.append(Paragraph(f"<b>Action:</b> {rec.get('action')}", styles['Normal']))
            story.append(Paragraph(f"<b>Severity:</b> {rec.get('severity')}", styles['Normal']))
            story.append(Paragraph(f"<b>Reason:</b> {rec.get('reason', rec.get('reasoning', ''))}", styles['Normal']))
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No specific recommendations at this time.", styles['Normal']))
        
    # Build PDF
    try:
        doc.build(story)
        logger.info(f"PDF report generated successfully at {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to generate PDF: {e}")
        return ""

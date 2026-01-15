"""
Utilitaires et exemples d'utilisation du système de détection et suivi
"""

import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConfigLoader:
    """Chargeur de configuration JSON"""
    
    @staticmethod
    def load_config(config_path: str = "config/config.json") -> Dict:
        """Charge la configuration principale"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Configuration non trouvée: {config_path}")
            return {}
    
    @staticmethod
    def load_zones(zones_path: str = "config/zones_config.json") -> Dict:
        """Charge la configuration des zones"""
        try:
            with open(zones_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Configuration zones non trouvée: {zones_path}")
            return {}


class LogAnalyzer:
    """Analyseur des logs de détection"""
    
    def __init__(self, log_file: str = "detection_log.json"):
        self.log_file = log_file
        self.data = self.load_logs()
    
    def load_logs(self) -> Dict:
        """Charge les logs"""
        if not Path(self.log_file).exists():
            return {}
        
        with open(self.log_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_summary(self) -> Dict:
        """Génère un résumé des résultats"""
        if not self.data:
            return {}
        
        detections = self.data.get('detections', [])
        alerts = self.data.get('alerts', [])
        tracks = self.data.get('tracks', [])
        
        # Compter les objets par classe
        class_counts = {}
        for det in detections:
            class_name = det.get('class', 'unknown')
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Compter les alertes par type
        alert_counts = {}
        for alert in alerts:
            alert_type = alert.get('type', 'unknown')
            alert_counts[alert_type] = alert_counts.get(alert_type, 0) + 1
        
        # Compter les pistes uniques
        unique_tracks = len(set(track.get('track_id') for track in tracks))
        
        return {
            'total_frames': self.data.get('total_frames', 0),
            'total_detections': len(detections),
            'detections_by_class': class_counts,
            'total_alerts': len(alerts),
            'alerts_by_type': alert_counts,
            'unique_tracks': unique_tracks,
            'average_detections_per_frame': len(detections) / max(self.data.get('total_frames', 1), 1)
        }
    
    def print_summary(self):
        """Affiche un résumé formaté"""
        summary = self.get_summary()
        if not summary:
            print("Aucune donnée disponible")
            return
        
        print(f"""
╔════════════════════════════════════════════════════════════╗
║                    RÉSUMÉ DE L'ANALYSE                    ║
╚════════════════════════════════════════════════════════════╝

📊 STATISTIQUES GLOBALES:
  Total de frames:        {summary['total_frames']}
  Détections totales:     {summary['total_detections']}
  Pistes uniques:         {summary['unique_tracks']}
  Détections/frame:       {summary['average_detections_per_frame']:.2f}

🎯 OBJETS DÉTECTÉS:
""")
        for class_name, count in summary['detections_by_class'].items():
            percentage = (count / max(summary['total_detections'], 1)) * 100
            print(f"  {class_name:15} {count:5} détections ({percentage:5.1f}%)")
        
        print(f"""
🚨 ALERTES:
  Total d'alertes:        {summary['total_alerts']}
""")
        for alert_type, count in summary['alerts_by_type'].items():
            print(f"  {alert_type:20} {count} alertes")
        
        print(f"""
╚════════════════════════════════════════════════════════════╝
""")
    
    def export_trajectories(self, output_file: str = "trajectories.json"):
        """Exporte les trajectoires complètes"""
        if not self.data:
            return
        
        tracks = self.data.get('tracks', [])
        
        # Grouper par track_id
        trajectories = {}
        for track_data in tracks:
            track_id = track_data['track_id']
            if track_id not in trajectories:
                trajectories[track_id] = {
                    'track_id': track_id,
                    'class': track_data.get('class', 'unknown'),
                    'start_point': track_data.get('start_point'),
                    'positions': []
                }
            trajectories[track_id]['positions'].append({
                'frame': track_data.get('frame'),
                'position': track_data.get('current_position')
            })
        
        # Ajouter les points finaux
        for track_id, traj in trajectories.items():
            if traj['positions']:
                traj['end_point'] = traj['positions'][-1]['position']
        
        # Sauvegarder
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(list(trajectories.values()), f, indent=2, default=str)
        
        logger.info(f"Trajectoires exportées: {output_file}")
        return trajectories


class VideoConverter:
    """Convertisseur de vidéos"""
    
    @staticmethod
    def check_video_format(video_path: str) -> Dict:
        """Vérifie le format d'une vidéo"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {'valid': False, 'error': 'Impossible d\'ouvrir la vidéo'}
        
        info = {
            'valid': True,
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': int(cap.get(cv2.CAP_PROP_FPS)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'codec': int(cap.get(cv2.CAP_PROP_FOURCC))
        }
        
        cap.release()
        return info
    
    @staticmethod
    def print_video_info(video_path: str):
        """Affiche les informations d'une vidéo"""
        info = VideoConverter.check_video_format(video_path)
        
        if not info['valid']:
            print(f"❌ {info['error']}")
            return
        
        print(f"""
╔════════════════════════════════════════════════════════════╗
║               INFORMATIONS VIDÉO                           ║
╚════════════════════════════════════════════════════════════╝

Fichier:        {video_path}
Résolution:     {info['width']} x {info['height']} pixels
FPS:            {info['fps']}
Total frames:   {info['total_frames']}
Durée (approx): {info['total_frames'] / max(info['fps'], 1):.2f} secondes
Codec:          {info['codec']}

╚════════════════════════════════════════════════════════════╝
        """)


class ExampleScripts:
    """Exemples d'utilisation"""
    
    @staticmethod
    def example_1_basic_usage():
        """Exemple 1: Utilisation basique"""
        print("""
# EXEMPLE 1: Utilisation Basique

from main import VideoProcessor

# Créer le processeur
processor = VideoProcessor("videos/video.mp4", "outputs/result.mp4")

# Ajouter une zone d'alerte (rectangle)
processor.alert_manager.set_rectangle_zone(100, 100, 500, 400)

# Traiter la vidéo
processor.process_video()

# Les résultats seront dans:
# - outputs/result.mp4 (vidéo traitée)
# - detection_log.json (logs des détections)
        """)
    
    @staticmethod
    def example_2_advanced_zones():
        """Exemple 2: Zones avancées"""
        print("""
# EXEMPLE 2: Zones d'alerte Avancées

from main import VideoProcessor

processor = VideoProcessor("videos/video.mp4", "outputs/result.mp4")

# Zone polygonale complexe
zone_points = [
    (100, 100),   # Point 1
    (500, 100),   # Point 2
    (600, 300),   # Point 3
    (550, 500),   # Point 4
    (100, 400)    # Point 5
]
processor.alert_manager.add_zone(zone_points)

# Ajouter une deuxième zone
processor.alert_manager.set_rectangle_zone(600, 100, 900, 400)

# Traiter
processor.process_video()
        """)
    
    @staticmethod
    def example_3_custom_detection():
        """Exemple 3: Détecteur personnalisé"""
        print("""
# EXEMPLE 3: Utiliser YOLOv8 Réel

from main import VideoProcessor, ObjectDetector, Detection
from ultralytics import YOLO

class YOLOv8Detector(ObjectDetector):
    def __init__(self, model_name="yolov8n.pt"):
        self.model = YOLO(model_name)
    
    def detect(self, frame):
        results = self.model(frame)
        detections = []
        
        for r in results:
            for *xyxy, conf, cls in r.boxes.data:
                x1, y1, x2, y2 = map(int, xyxy)
                detection = Detection(
                    class_name=self.model.names[int(cls)],
                    class_id=int(cls),
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    center=((x1+x2)//2, (y1+y2)//2)
                )
                detections.append(detection)
        
        return detections

# Utiliser
processor = VideoProcessor("videos/video.mp4", "outputs/result.mp4")
processor.detector = YOLOv8Detector("yolov8m.pt")  # Medium model
processor.alert_manager.set_rectangle_zone(100, 100, 500, 400)
processor.process_video()
        """)
    
    @staticmethod
    def example_4_analysis():
        """Exemple 4: Analyse des résultats"""
        print("""
# EXEMPLE 4: Analyser les Résultats

from utils import LogAnalyzer

analyzer = LogAnalyzer("detection_log.json")

# Résumé
analyzer.print_summary()

# Obtenir le résumé en dictionnaire
summary = analyzer.get_summary()
print(f"Total d'alertes: {summary['total_alerts']}")

# Exporter les trajectoires
trajectories = analyzer.export_trajectories("trajectories.json")
        """)


# Fonction d'aide générale
def help_menu():
    """Affiche le menu d'aide"""
    print("""
╔════════════════════════════════════════════════════════════╗  
║              AIDE ET EXEMPLES D'UTILISATION               ║       
╚════════════════════════════════════════════════════════════╝

INSTALLATION:
  python setup_env.py --install
  
CONFIGURATION ZONES (Interactif):
  python zone_configurator.py videos/video.mp4
  
TRAITEMENT VIDÉO:
  python main.py
  
ANALYSE RÉSULTATS:
  python -c "from utils import LogAnalyzer; \\
             LogAnalyzer().print_summary()"

VÉRIFIER VIDÉO:
  python -c "from utils import VideoConverter; \\
             VideoConverter.print_video_info('videos/video.mp4')"

EXEMPLES DE CODE:
  python -c "from utils import ExampleScripts; \\
             ExampleScripts.example_1_basic_usage()"
             
  python -c "from utils import ExampleScripts; \\
             ExampleScripts.example_2_advanced_zones()"
             
  python -c "from utils import ExampleScripts; \\
             ExampleScripts.example_3_custom_detection()"
             
  python -c "from utils import ExampleScripts; \\
             ExampleScripts.example_4_analysis()"

STRUCTURE FICHIERS:
  project/
  ├── main.py                 # Script principal
  ├── utils.py                # Utilitaires (ce fichier)
  ├── zone_configurator.py    # Configuration zones
  ├── setup_env.py            # Installation
  ├── requirements.txt        # Dépendances
  ├── README.md              # Documentation
  ├── config/
  │   ├── config.json
  │   └── zones_config.json
  ├── videos/
  │   └── video.mp4          # Votre vidéo
  └── outputs/
      ├── output_processed.mp4
      └── detection_log.json

SUPPORT:
  Consulter README.md pour documentation complète
  Consulter docs/ARCHITECTURE.md pour détails techniques

╚════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "help":
            help_menu()
        elif command == "analyze":
            analyzer = LogAnalyzer()
            analyzer.print_summary()
        elif command == "video-info":
            if len(sys.argv) > 2:
                VideoConverter.print_video_info(sys.argv[2])
            else:
                VideoConverter.print_video_info("videos/video.mp4")
        elif command == "examples":
            print("\n===== EXEMPLE 1 =====")
            ExampleScripts.example_1_basic_usage()
            print("\n===== EXEMPLE 2 =====")
            ExampleScripts.example_2_advanced_zones()
            print("\n===== EXEMPLE 3 =====")
            ExampleScripts.example_3_custom_detection()
            print("\n===== EXEMPLE 4 =====")
            ExampleScripts.example_4_analysis()
        else:
            help_menu()
    else:
        help_menu()
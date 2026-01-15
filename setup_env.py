#!/usr/bin/env python3
"""
Script d'installation automatique de l'environnement
Utilisation: python setup_env.py
"""

import os
import sys
import subprocess
import json
from pathlib import Path

class SetupManager:
    """Gestionnaire d'installation"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.folders = ['config', 'videos', 'outputs', 'docs']
        self.config_files = ['config.json', 'zones_config.json']
        
    def print_header(self, text):
        """Affiche un titre"""
        print(f"\n{'='*60}")
        print(f"  {text}")
        print(f"{'='*60}\n")
    
    def create_directory_structure(self):
        """Crée la structure de dossiers"""
        self.print_header("📁 Création de la structure de dossiers")
        
        for folder in self.folders:
            path = self.project_root / folder
            path.mkdir(exist_ok=True)
            print(f"✅ Dossier créé: {path}")
    
    def create_config_files(self):
        """Crée les fichiers de configuration par défaut"""
        self.print_header("⚙️ Création des fichiers de configuration")
        
        # config.json
        config = {
            "detection": {
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "model": "yolov8n.pt"
            },
            "tracking": {
                "max_distance": 50,
                "max_age": 30,
                "min_trajectory_length": 5
            },
            "alert_zones": [
                {
                    "zone_id": 0,
                    "name": "Zone d'entrée",
                    "type": "rectangle",
                    "coordinates": [100, 100, 500, 400],
                    "enabled": True
                }
            ],
            "video": {
                "output_fps": 30,
                "output_codec": "mp4v",
                "output_quality": "high"
            },
            "logging": {
                "level": "INFO",
                "save_logs": True,
                "log_file": "detection_log.json"
            }
        }
        
        config_path = self.project_root / "config" / "config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"✅ Configuration créée: {config_path}")
        
        # zones_config.json
        zones = {
            "zones": [
                {
                    "id": 0,
                    "name": "Entrée principale",
                    "type": "rectangle",
                    "points": [[100, 100], [500, 100], [500, 400], [100, 400]],
                    "alert_enabled": True
                },
                {
                    "id": 1,
                    "name": "Zone sensible",
                    "type": "polygon",
                    "points": [[600, 150], [800, 150], [900, 400], [700, 450], [550, 350]],
                    "alert_enabled": True
                }
            ],
            "global": {
                "show_zones": True,
                "zone_color_rgb": [0, 255, 255],
                "zone_thickness": 2
            }
        }
        
        zones_path = self.project_root / "config" / "zones_config.json"
        with open(zones_path, 'w', encoding='utf-8') as f:
            json.dump(zones, f, indent=2, ensure_ascii=False)
        print(f"✅ Configuration zones créée: {zones_path}")
    
    def create_requirements_txt(self):
        """Vérifie que requirements.txt existe"""
        self.print_header("📦 Gestion des dépendances")
        
        req_path = self.project_root / "requirements.txt"
        if req_path.exists():
            print(f"✅ requirements.txt trouvé")
        else:
            print(f"⚠️ requirements.txt non trouvé, en créant un...")
            self.create_requirements_file()
    
    def create_requirements_file(self):
        """Crée le fichier requirements.txt"""
        requirements = """opencv-python==4.8.1.78
opencv-contrib-python==4.8.1.78
numpy==1.24.3
ultralytics==8.0.232
torch==2.1.1
torchvision==0.16.1
Pillow==10.0.1
pyyaml==6.0.1
scipy==1.11.4
matplotlib==3.8.2
tqdm==4.66.1
requests==2.31.0
python-dotenv==1.0.0
"""
        req_path = self.project_root / "requirements.txt"
        with open(req_path, 'w') as f:
            f.write(requirements)
        print(f"✅ requirements.txt créé")
    
    def check_python_version(self):
        """Vérifie la version Python"""
        self.print_header("🐍 Vérification Python")
        
        version = sys.version_info
        if version.major >= 3 and version.minor >= 8:
            print(f"✅ Python {version.major}.{version.minor}.{version.micro} OK")
            return True
        else:
            print(f"❌ Python 3.8+ requis (actuellement {version.major}.{version.minor})")
            return False
    
    def install_dependencies(self, install=False):
        """Install les dépendances"""
        self.print_header("⬇️ Installation des dépendances")
        
        if not install:
            print("Commande à exécuter pour installer les dépendances:")
            print("  pip install -r requirements.txt")
            print("\nOu exécuter: python setup_env.py --install")
            return
        
        try:
            print("Installation en cours... cela peut prendre plusieurs minutes")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Dépendances installées avec succès")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erreur lors de l'installation: {e}")
            return False
        return True
    
    def create_documentation(self):
        """Crée la documentation additionnelle"""
        self.print_header("📚 Création de la documentation")
        
        architecture_doc = """# Architecture Technique

## Vue d'ensemble
Le système suit une architecture modulaire en pipeline:

```
Vidéo → Détection → Tracking → Alerte → Visualisation → Sortie
```

## Composants principaux

### 1. ObjectDetector
- Classe: `ObjectDetector`
- Entrée: Frame vidéo (numpy array BGR)
- Sortie: Liste de `Detection` objects
- Méthode: YOLOv8 (configurable)

### 2. MultiObjectTracker
- Classe: `MultiObjectTracker`
- Algorithme: Appariement distance euclidienne
- Sortie: Dict[track_id → Track]
- Paramètres: max_distance, max_age

### 3. AlertZoneManager
- Classe: `AlertZoneManager`
- Test spatial: Point-in-polygon
- Entrée: Pistes + Zones polygonales
- Sortie: Liste d'alertes

### 4. VideoProcessor
- Classe: `VideoProcessor`
- Orchestration du pipeline
- Gestion E/S vidéo
- Logging et statistiques

## Data Flow Détaillé

### Frame Processing Loop
```python
for each frame:
    1. Read frame from video
    2. Run ObjectDetector.detect(frame)
       → List[Detection]
    3. Run MultiObjectTracker.update(detections)
       → Dict[int, Track]
    4. Run AlertZoneManager.process_tracks(tracks)
       → List[Alert]
    5. Visualize results
    6. Write to output video
    7. Log data
```

### Detection Process
```
Input Frame (H x W x 3)
    ↓
[Preprocessing]
  - Resize if needed
  - Normalize
    ↓
[YOLOv8 Model]
  - Forward pass
  - NMS filtering
    ↓
[Post-processing]
  - Filter by confidence
  - Extract bboxes
  - Calculate centers
    ↓
Output: List[Detection]
```

### Tracking Process
```
Current Detections + Previous Tracks
    ↓
[Cost Matrix]
  - Distance calculation
  - Build D_ij matrix
    ↓
[Hungarian Algorithm]
  (or simple greedy matching)
    ↓
[Update Tracks]
  - Matched: Update position, add to trajectory
  - Unmatched Detection: Create new track
  - Unmatched Track: Mark as inactive
    ↓
Output: Updated Tracks
```

## Configuration et Paramètres

### Detection Parameters
```json
{
  "confidence_threshold": 0.5,      // 0.0-1.0
  "nms_threshold": 0.4,             // Non-max suppression
  "model": "yolov8n.pt"             // Taille du modèle
}
```

### Tracking Parameters
```json
{
  "max_distance": 50,               // pixels
  "max_age": 30,                    // frames
  "min_trajectory_length": 5        // frames minimums
}
```

### Performance Considerations
- Resolution: Higher = Better accuracy, Lower FPS
- Model size: nano < small < medium < large
- GPU: Significantly faster than CPU
- Batch processing: Not implemented but possible

## Extensibilité

### Ajouter un nouveau détecteur
```python
class CustomDetector(ObjectDetector):
    def detect(self, frame):
        # Custom implementation
        return detections
```

### Ajouter une nouvelle stratégie de tracking
```python
class AdvancedTracker(MultiObjectTracker):
    def _match_detections(self, detections):
        # Implement Hungarian algorithm
        return matched_pairs, unmatched_det, unmatched_trk
```

### Ajouter des actions d'alerte
```python
alert_manager.on_zone_entry = lambda track: send_email()
alert_manager.on_zone_exit = lambda track: update_database()
```

## Limitations Actuelles
1. Pas de gestion d'occlusions
2. Appariement basique (pas Hungarian)
3. Pas d'apprentissage de modèle
4. Zones statiques uniquement

## Améliorations Futures
- [ ] Algorithme Hungarian pour appariement optimal
- [ ] Kalman Filter pour prédiction
- [ ] Re-identification (ReID) pour occlusions
- [ ] Zones dynamiques (ronde caméra)
- [ ] Deep SORT ou Similar
- [ ] Multi-camera tracking
"""
        
        docs_path = self.project_root / "docs" / "ARCHITECTURE.md"
        with open(docs_path, 'w', encoding='utf-8') as f:
            f.write(architecture_doc)
        print(f"✅ Architecture documentation créée")
    
    def run(self, install=False):
        """Exécute toute la configuration"""
        print("""
╔════════════════════════════════════════════════════════════╗
║   INSTALLATION - Système Détection et Suivi d'Objets      ║
╚════════════════════════════════════════════════════════════╝
        """)
        
        # Vérifications
        if not self.check_python_version():
            return False
        
        # Création structure
        self.create_directory_structure()
        self.create_config_files()
        self.create_requirements_txt()
        self.create_documentation()
        
        # Installation dépendances
        if install:
            self.install_dependencies(install=True)
        else:
            self.install_dependencies(install=False)
        
        # Résumé final
        self.print_header("✅ Installation Terminée")
        print(f"""
Prochaines étapes:

1. Installer les dépendances (si pas encore fait):
   pip install -r requirements.txt

2. Placer votre vidéo:
   cp video.mp4 videos/

3. Configurer les zones (optionnel):
   Éditer: config/zones_config.json

4. Lancer le traitement:
   python main.py

Fichiers créés:
  ✓ config/config.json
  ✓ config/zones_config.json
  ✓ docs/ARCHITECTURE.md
  ✓ dossiers: videos/, outputs/

Documentation:
  - README.md (guide utilisateur)
  - docs/ARCHITECTURE.md (détails techniques)
        """)
        return True

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Installation automatique du projet"
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Installer les dépendances Python"
    )
    
    args = parser.parse_args()
    
    manager = SetupManager()
    success = manager.run(install=args.install)
    
    sys.exit(0 if success else 1)
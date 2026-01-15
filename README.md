# Système de Détection et Suivi d'Objets avec Alerte de Zone
**Autheur** : KEGDIGOMA Ditoma

## 📋 Vue d'ensemble du projet

Ce système réalise une détection intelligente d'objets, un suivi multi-cible en temps réel et un système d'alerte basé sur des zones géographiques définies dans les vidéos de surveillance.

### Fonctionnalités principales
- ✅ Classification automatique des objets (personnes, véhicules, animaux, etc.)
- ✅ Suivi multi-objets avec assignation d'ID unique
- ✅ Tracking de trajectoire (point de départ, point d'arrivée)
- ✅ Détection d'entrée/sortie dans les zones d'alerte
- ✅ Génération de vidéo annotée avec résultats
- ✅ Logging détaillé en JSON

---

## 📁 Structure du projet

```
project/
├── main.py                 # Script principal
├── requirements.txt        # Dépendances Python
├── README.md              # Cette documentation
├── config/                 # definition des zones d'alertes ...
│   └── config.json        # Configuration des zones
├── videos/
│   └── video.mp4          # Vidéo d'entrée
├── outputs/
│   ├── output_processed.mp4       # Vidéo traitée
│   └── detection_log.json         # Logs détaillés
└── docs/
    └── ARCHITECTURE.md    # Architecture technique
```

---

## 🚀 Installation et Setup

### 1. Prérequis
- Python 3.8+
- pip (gestionnaire de paquets)
- 4GB RAM minimum
- GPU recommandé (CUDA 11.8+)

### 2. Installation de l'environnement

```bash
# Cloner ou télécharger le projet
cd object-detection-tracking

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Sous Windows:
venv\Scripts\activate
# Sous Linux/Mac:
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### 3. Configuration YOLOv8 (optionnel mais recommandé)

Pour utiliser le vrai modèle YOLOv8 au lieu de la détection basée sur contours:

```python
# Dans main.py, remplacer la classe ObjectDetector par:
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')  # nano, small, medium, large, xlarge
    
    def detect(self, frame):
        results = self.model(frame)
        detections = []
        for r in results:
            for *xyxy, conf, cls in r.boxes.data:
                detections.append(Detection(
                    class_name=self.model.names[int(cls)],
                    class_id=int(cls),
                    confidence=float(conf),
                    bbox=tuple(map(int, xyxy)),
                    center=None
                ))
        return detections
```

---

## 📊 LIVRABLE 1: Description des Données

### Données d'entrée
- **Type**: Vidéo (MP4, AVI, MOV)
- **Résolution**: Recommandée 1280x720 ou supérieure
- **Frame rate**: 24-30 fps
- **Format vidéo**: H.264/H.265

### Structure de sortie (detection_log.json)

```json
{
  "total_frames": 1500,
  "detections": [
    {
      "frame": 1,
      "class": "personne",
      "confidence": 0.95,
      "bbox": [100, 50, 200, 400],
      "center": [150, 225]
    }
  ],
  "tracks": [
    {
      "frame": 10,
      "track_id": 0,
      "class": "personne",
      "start_point": [150, 225],
      "current_position": [155, 230],
      "trajectory_length": 10,
      "in_alert_zone": false
    }
  ],
  "alerts": [
    {
      "type": "ZONE_ENTRY",
      "track_id": 0,
      "object_type": "personne",
      "position": [250, 300],
      "zone_id": 0,
      "timestamp": "2024-01-15T10:30:45.123456"
    }
  ]
}
```

---

## 🏗️ LIVRABLE 2: Architecture du Réseau

### Modules principaux

#### 1. **ObjectDetector**
```
Entrée: Frame vidéo (BGR)
    ↓
[Prétraitement: GaussianBlur, Threshold]
    ↓
[Détection de contours (ou YOLOv8)]
    ↓
[Filtrage par taille et confiance]
    ↓
Sortie: Liste de Detections
```

#### 2. **MultiObjectTracker**
```
Entrée: Listes de détections par frame
    ↓
[Appariement détections-pistes: Distance euclidienne]
    ↓
[Mise à jour trajectoires]
    ↓
[Suppression pistes inactives]
    ↓
Sortie: Dict[track_id → Track]
```

#### 3. **AlertZoneManager**
```
Entrée: Pistes actualisées + Zones (polygones)
    ↓
[Test point-in-polygon (cv2.pointPolygonTest)]
    ↓
[Détection entrée/sortie]
    ↓
[Génération alertes]
    ↓
Sortie: Liste d'alertes
```

### Flux de traitement complet
```
Vidéo
  ↓
[VideoProcessor]
  ├→ [ObjectDetector] → Detections
  ├→ [MultiObjectTracker] → Tracks
  ├→ [AlertZoneManager] → Alerts
  ├→ [Visualisation]
  └→ [Logging]
  ↓
Vidéo annotée + JSON logs
```

---

## 📍 LIVRABLE 3: Trajectoire des Objets (Single Target Tracking)

### Données de trajectoire

Chaque objet suivi contient:

```python
Track {
    track_id: int          # Identifiant unique (0, 1, 2, ...)
    class_name: str        # Type d'objet ("personne", "voiture", etc.)
    start_point: (x, y)    # Coordonnée initiale
    current_position: (x, y)  # Position actuelle
    trajectory: deque      # Historique de tous les points [P0, P1, P2, ...]
    status: str           # "active" ou "exited"
}
```

### Exemple de tracking

```
Frame 1:  Personne détectée à (100, 200) → ID:0 créé
Frame 2:  Personne à (105, 205) → ID:0 mis à jour
Frame 3:  Personne à (110, 210) → ID:0 mis à jour
...
Frame 50: Personne quitte l'image → ID:0 marqué "exited"

Résultat:
- Nom: Personne
- Type: personne
- Point de départ: (100, 200)
- Point d'arrivée: (280, 350)
- Trajectoire: 50 points capturés
- Distance totale: ~254 pixels
```

### Extraction des trajectoires

```json
{
  "track_id": 0,
  "object_type": "personne",
  "start_point": [100, 200],
  "end_point": [280, 350],
  "total_frames": 50,
  "trajectory_points": [
    [100, 200], [105, 205], [110, 210], ...
  ],
  "distance_traveled": 254.5,
  "average_speed_px_per_frame": 5.09
}
```

---

## 🚨 LIVRABLE 4: Zone d'Alerte

### Configuration des zones

#### Méthode 1: Zone rectangulaire (Simple)
```python
processor.alert_manager.set_rectangle_zone(
    x1=100, y1=100,    # Coin supérieur-gauche
    x2=500, y2=400     # Coin inférieur-droit
)
```

#### Méthode 2: Zone polygonale (Avancé)
```python
points = [
    (100, 100),  # Point 1
    (500, 100),  # Point 2
    (550, 400),  # Point 3
    (50, 400)    # Point 4
]
processor.alert_manager.add_zone(points)
```

### Logique d'alerte

```
Pour chaque objet suivi:
  1. Récupérer position actuelle
  2. Tester si position ∈ Zone
  3. Si OUI:
     - Si première fois → Générer ZONE_ENTRY
     - Si déjà dedans → Continuer suivi
  4. Si NON:
     - Si était dedans → Générer ZONE_EXIT
```

### Structure d'alerte

```python
Alert {
    type: "ZONE_ENTRY" | "ZONE_EXIT",
    track_id: int,
    object_type: str,           # "personne", "voiture", etc.
    position: (x, y),           # Coordonnée de l'alerte
    zone_id: int,               # ID de la zone
    duration: float,            # Durée dans la zone (secondes)
    timestamp: ISO8601 string   # "2024-01-15T10:30:45.123456"
}
```

### Exemple de suivi dans zone d'alerte

```
Frame 1-5: Objet en dehors de zone → Pas d'alerte
Frame 6: Objet entre dans zone
         ⚠️ ALERTE: ZONE_ENTRY - personne (ID:0) à (250, 250)
Frame 7-15: Objet dans zone
Frame 16: Objet sort de zone
          ℹ️ INFO: ZONE_EXIT - personne (ID:0) - Durée: 10 frames (0.33 sec)
```

---

## 🎯 Utilisation

### 1. Préparation
```bash
# Placer votre vidéo dans le dossier videos/
cp ma_video.mp4 videos/
```

### 2. Configuration
```python
# Dans main.py, modifier:
video_path = "videos/ma_video.mp4"

# Définir les zones d'alerte
processor.alert_manager.set_rectangle_zone(100, 100, 500, 400)
processor.alert_manager.set_rectangle_zone(600, 100, 900, 400)  # Zone 2
```

### 3. Exécution
```bash
python main.py
```

### 4. Résultats
- **Vidéo annotée**: `outputs/output_processed.mp4`
- **Logs détaillés**: `outputs/detection_log.json`
- **Affichage temps réel**: Fenêtre OpenCV

---

## 📈 Optimisation et Paramètres

### Tuning pour meilleure détection

```python
# Détecteur
ObjectDetector(confidence_threshold=0.6)  # 0.5-0.95

# Tracker
MultiObjectTracker(
    max_distance=50,    # Distance max d'appariement (pixels)
    max_age=30          # Nombre de frames avant suppression
)

# Prétraitement vidéo
processor.detector.confidence_threshold = 0.7  # Plus stricte
```

### Performance

| Résolution | FPS | GPU 4GB | GPU 8GB |
|------------|-----|---------|---------|
| 1280x720  | 15  | ✅      | ✅      |
| 1920x1080 | 10  | ⚠️      | ✅      |
| 3840x2160 | 3   | ❌      | ⚠️      |

---

## 🔧 Dépannage

### Problème: "Impossible d'ouvrir la vidéo"
```bash
# Vérifier format vidéo
ffprobe video.mp4

# Convertir si nécessaire
ffmpeg -i video.mov -c:v libx264 video.mp4
```

### Problème: Peu de détections
```python
# Réduire le threshold
detector.confidence_threshold = 0.4

# Utiliser un meilleur modèle YOLOv8
model = YOLO('yolov8m.pt')  # small → medium
```

### Problème: Suivi instable
```python
# Augmenter distance d'appariement
tracker = MultiObjectTracker(max_distance=80)
```

---

## 📦 Livrables finaux

Avant remise, vérifier:
```
✅ main.py - Code complet et commenté
✅ requirements.txt - Toutes dépendances
✅ README.md - Documentation (ce fichier)
✅ videos/ - Vidéo d'entrée
✅ outputs/ - Vidéo traitée + logs JSON
✅ setup_env.sh / setup_env.bat - Scripts setup
```

### Packaging
```bash
# Créer archive
zip -r object-tracking-project.zip . \
    -x "outputs/*" "*.pyc" "__pycache__/*" ".git/*"

# Inclure seulement essentiels
# - Code source (.py)
# - requirements.txt
# - README.md
# - dossier videos/ (optionnel)
```

---

## 📞 Support et Extensions

### Intégrations possibles
- Webhooks pour alertes externes
- Base de données pour archivage
- Dashboard temps réel (Streamlit/Flask)
- Export en divers formats (CSV, XML)
- Statistiques avancées

### Contact
Pour questions/améliorations, consulter la documentation YOLOv8:
https://docs.ultralytics.com/

---

**Version**: 1.0
**Dernière mise à jour**: Janvier 2025
**License**: MIT

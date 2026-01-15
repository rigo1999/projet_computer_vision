# Architecture Technique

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

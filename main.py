import cv2
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Tuple, Dict
import json
from datetime import datetime
import logging
import os

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Detection:
    """Représente une détection d'objet"""
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]
    
    def __post_init__(self):
        """Calcule le centre si non fourni"""
        if not self.center:
            x1, y1, x2, y2 = self.bbox
            self.center = ((x1 + x2) // 2, (y1 + y2) // 2)

@dataclass
class Track:
    """Représente la trajectoire d'un objet suivi"""
    track_id: int
    class_name: str
    class_id: int
    trajectory: deque  # Liste des points (x, y)
    start_point: Tuple[int, int]
    current_position: Tuple[int, int]
    in_alert_zone: bool = False
    alert_start_time: datetime = None
    status: str = "active"  # active, exited
    
    def __init__(self, track_id, class_name, class_id, start_point, max_trajectory=100):
        self.track_id = track_id
        self.class_name = class_name
        self.class_id = class_id
        self.trajectory = deque(maxlen=max_trajectory)
        self.start_point = start_point
        self.current_position = start_point
        self.trajectory.append(start_point)
        self.in_alert_zone = False
        self.alert_start_time = None
        self.status = "active"

class ObjectDetector:
    """Détecteur d'objets basé sur YOLOv8 (compatible OpenCV)"""
    
    #CLASS : ["helmet", "person", "handbag"]
    
    def __init__(self, confidence_threshold=0.5, model_path: str = "yolov8n.pt", device: str = None):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = {}
        self.use_model = False
        try:
            from ultralytics import YOLO  # type: ignore
            self.model = YOLO(model_path)
            # Récupérer les vrais noms de classe du modèle YOLOv8
            self.class_names = self.model.names  # Dict {class_id: class_name}
            if device is not None:
                try:
                    self.model.to(device)
                except Exception:
                    pass
            self.use_model = True
            logger.info(f"YOLO model loaded: {model_path}")
            logger.info(f"Classes disponibles: {list(self.class_names.values())}")
        except Exception as e:
            logger.warning(f"ultralytics YOLO non disponible: {e}. Utilisation du détecteur de démonstration.")
            self.class_names = {0: 'personne', 1: 'voiture', 2: 'moto', 3: 'helmet'}
            self.model = None
            self.use_model = False
        
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Détecte les objets dans une frame.
        Utilise ultralytics YOLO si disponible, sinon fallback de démonstration.
        """
        detections: List[Detection] = []

        if self.use_model and self.model is not None:
            try:
                results = self.model(frame)[0]

                # Extraire boîtes, confiance et classes. On gère plusieurs formats (tensor / list)
                try:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    confs = results.boxes.conf.cpu().numpy()
                    cls_ids = results.boxes.cls.cpu().numpy()
                except Exception:
                    boxes = results.boxes.xyxy.tolist()
                    confs = results.boxes.conf.tolist()
                    cls_ids = results.boxes.cls.tolist()

                for xyxy, conf, cls in zip(boxes, confs, cls_ids):
                    conf = float(conf)
                    if conf < self.confidence_threshold:
                        continue
                    x1, y1, x2, y2 = map(int, map(round, xyxy))
                    class_id = int(cls)
                    class_name = self.class_names.get(class_id, str(class_id))
                    det = Detection(
                        class_name=class_name,
                        class_id=class_id,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        center=((x1 + x2) // 2, (y1 + y2) // 2)
                    )
                    detections.append(det)
                return detections
            except Exception as e:
                logger.warning(f"Erreur lors de l'exécution du modèle YOLO: {e}. Utilisation du fallback.")

        # Fallback: implémentation de démonstration avec détection de contours
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Filtre par taille minimale
                x, y, w, h = cv2.boundingRect(contour)
                class_id = np.random.randint(0, len(self.class_names))
                class_name = self.class_names.get(class_id, str(class_id))
                detection = Detection(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=0.8,
                    bbox=(x, y, x + w, y + h),
                    center=(x + w // 2, y + h // 2)
                )
                detections.append(detection)

        return detections

class MultiObjectTracker:
    """Suivi multi-objets avec détection d'ID"""
    
    def __init__(self, max_distance=50, max_age=30):
        self.max_distance = max_distance
        self.max_age = max_age
        self.tracks: Dict[int, Track] = {}
        self.next_track_id = 0
        self.track_history = []
        
    def update(self, detections: List[Detection], frame_id: int) -> Dict[int, Track]:
        """Met à jour les pistes avec les nouvelles détections"""
        
        if not detections:
            self._clean_tracks()
            return self.tracks
        
        # Appariement des détections aux pistes existantes
        matched_pairs, unmatched_detections, unmatched_tracks = self._match_detections(detections)
        
        # Mise à jour des pistes appariées
        for track_id, det_idx in matched_pairs:
            detection = detections[det_idx]
            self.tracks[track_id].current_position = detection.center
            self.tracks[track_id].trajectory.append(detection.center)
            self.tracks[track_id].status = "active"
        
        # Création de nouvelles pistes
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            new_track = Track(
                track_id=self.next_track_id,
                class_name=detection.class_name,
                class_id=detection.class_id,
                start_point=detection.center
            )
            self.tracks[self.next_track_id] = new_track
            self.next_track_id += 1
        
        # Suppression des pistes inactives
        self._clean_tracks()
        
        return self.tracks
    
    def _match_detections(self, detections: List[Detection]) -> Tuple[List, List, List]:
        """Apparie les détections aux pistes existantes"""
        matched_pairs = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(self.tracks.keys())
        
        for track_id, track in self.tracks.items():
            best_dist = float('inf')
            best_det_idx = -1
            
            for det_idx, detection in enumerate(detections):
                if det_idx not in unmatched_detections:
                    continue
                
                dist = np.sqrt(
                    (track.current_position[0] - detection.center[0])**2 +
                    (track.current_position[1] - detection.center[1])**2
                )
                
                if dist < best_dist and dist < self.max_distance:
                    best_dist = dist
                    best_det_idx = det_idx
            
            if best_det_idx >= 0:
                matched_pairs.append((track_id, best_det_idx))
                unmatched_detections.remove(best_det_idx)
                unmatched_tracks.remove(track_id)
        
        return matched_pairs, unmatched_detections, unmatched_tracks
    
    def _clean_tracks(self):
        """Supprime les pistes inactives"""
        tracks_to_remove = [
            tid for tid, track in self.tracks.items()
            if track.status == "exited"
        ]
        for tid in tracks_to_remove:
            self.track_history.append(self.tracks.pop(tid))

class HeldObjectTracker:
    """Détecte et suit les objets tenus par les personnes"""
    
    def __init__(self, proximity_threshold: int = 150):
        """
        Args:
            proximity_threshold: Distance maximale entre le centre d'une personne 
                                et celui d'un objet pour considérer que l'objet est tenu
        """
        self.proximity_threshold = proximity_threshold
        self.held_objects: Dict[int, Dict] = {}  # track_id -> {'object_track_ids': [...], 'trajectory': [...]}
        self.new_holds = []
    
    def detect_held_objects(self, tracks: Dict[int, Track]) -> List[Dict]:
        """Détecte les objets tenus par les personnes et retourne les alertes"""
        self.new_holds = []
        current_alerts = []
        
        # Séparer les personnes et les objets (YOLOv8 retourne 'person' en anglais)
        persons = {tid: t for tid, t in tracks.items() if t.class_name == 'person'}
        objects = {tid: t for tid, t in tracks.items() if t.class_name != 'person'}
        
        held_this_frame = {}
        
        # Pour chaque personne, trouver les objets à proximité
        for person_id, person_track in persons.items():
            held_objects_ids = []
            
            for obj_id, obj_track in objects.items():
                # Calculer la distance entre la personne et l'objet
                dist = np.sqrt(
                    (person_track.current_position[0] - obj_track.current_position[0])**2 +
                    (person_track.current_position[1] - obj_track.current_position[1])**2
                )
                
                # Si l'objet est à proximité, il est considéré comme tenu
                if dist < self.proximity_threshold:
                    held_objects_ids.append(obj_id)
            
            held_this_frame[person_id] = held_objects_ids
            
            # Vérifier si c'est une nouvelle prise d'objet
            if person_id not in self.held_objects and held_objects_ids:
                self.held_objects[person_id] = {
                    'object_track_ids': held_objects_ids,
                    'trajectory': []
                }
                self.new_holds.append(person_id)
                
                for obj_id in held_objects_ids:
                    alert = {
                        'type': 'OBJECT_HELD',
                        'person_track_id': person_id,
                        'object_track_id': obj_id,
                        'object_type': objects[obj_id].class_name,
                        'position': person_track.current_position,
                        'timestamp': datetime.now().isoformat()
                    }
                    current_alerts.append(alert)
                    logger.warning(f"ALERTE: Personne (ID:{person_id}) tient {objects[obj_id].class_name} (ID:{obj_id})")
            
            # Mettre à jour la trajectoire des objets tenus
            if person_id in self.held_objects:
                for obj_id in held_objects_ids:
                    if obj_id in objects:
                        self.held_objects[person_id]['trajectory'].append({
                            'object_id': obj_id,
                            'position': objects[obj_id].current_position,
                            'timestamp': datetime.now().isoformat()
                        })
        
        # Nettoyer les objets qui ne sont plus tenus
        persons_to_remove = [pid for pid in self.held_objects.keys() if pid not in held_this_frame]
        for pid in persons_to_remove:
            logger.info(f"Personne (ID:{pid}) a lâché l'objet. Trajectoire enregistrée.")
            del self.held_objects[pid]
        
        return current_alerts
    
    def get_held_objects_data(self) -> Dict:
        """Retourne les données des objets tenus pour enregistrement"""
        return self.held_objects.copy()

class AlertZoneManager:
    """Gère les zones d'alerte"""
    
    def __init__(self, sound_path: str = "alert.wav"):
        self.alert_zones: List[np.ndarray] = []
        self.alerts: List[Dict] = []
        self.sound_path = sound_path
        # prefer absolute path relative to project root
        if not os.path.isabs(self.sound_path):
            self.sound_path = os.path.join(os.getcwd(), self.sound_path)
        
    def add_zone(self, points: List[Tuple[int, int]]):
        """Ajoute une zone d'alerte (polygone)"""
        zone = np.array(points, dtype=np.int32)
        self.alert_zones.append(zone)
        logger.info(f"Zone d'alerte ajoutée: {points}")
    
    def set_rectangle_zone(self, x1: int, y1: int, x2: int, y2: int):
        """Définit une zone d'alerte rectangulaire"""
        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        self.add_zone(points)
    
    def check_point_in_zone(self, point: Tuple[int, int]) -> int:
        """Vérifie si un point est dans une zone d'alerte"""
        for zone_idx, zone in enumerate(self.alert_zones):
            if cv2.pointPolygonTest(zone, point, False) >= 0:
                return zone_idx
        return -1
    
    def process_tracks(self, tracks: Dict[int, Track]) -> List[Dict]:
        """Traite les pistes et génère les alertes"""
        current_alerts = []
        
        for track_id, track in tracks.items():
            zone_id = self.check_point_in_zone(track.current_position)
            
            if zone_id >= 0:  # L'objet est dans une zone
                if not track.in_alert_zone:
                    # Nouvelle entrée dans la zone
                    track.in_alert_zone = True
                    track.alert_start_time = datetime.now()
                    alert = {
                        'type': 'ZONE_ENTRY',
                        'track_id': track_id,
                        'object_type': track.class_name,
                        'position': track.current_position,
                        'zone_id': zone_id,
                        'timestamp': datetime.now().isoformat()
                    }
                    self.alerts.append(alert)
                    current_alerts.append(alert)
                    # Jouer le son d'alerte (si disponible)
                    try:
                        self._play_alert_sound()
                    except Exception as e:
                        logger.warning(f"Impossible de jouer le son d'alerte: {e}")
                    logger.warning(f"ALERTE: {track.class_name} (ID:{track_id}) dans zone {zone_id}")
            else:
                if track.in_alert_zone:
                    # Sortie de la zone
                    alert = {
                        'type': 'ZONE_EXIT',
                        'track_id': track_id,
                        'object_type': track.class_name,
                        'position': track.current_position,
                        'zone_id': -1,
                        'duration': (datetime.now() - track.alert_start_time).total_seconds(),
                        'timestamp': datetime.now().isoformat()
                    }
                    self.alerts.append(alert)
                    current_alerts.append(alert)
                    track.in_alert_zone = False
                    logger.info(f"Objet {track.class_name} (ID:{track_id}) a quitté la zone")
        
        return current_alerts

    def _play_alert_sound(self):
        """Joue `self.sound_path` de manière asynchrone sur Windows (winsound)."""
        if not os.path.exists(self.sound_path):
            logger.warning(f"Fichier son introuvable: {self.sound_path}")
            return

        # Essayez winsound (Windows stdlib) en priorité
        try:
            import winsound
            winsound.PlaySound(self.sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        except Exception:
            pass

        # Sinon, essayer simpleaudio si installé
        try:
            import simpleaudio as sa
            wave_obj = sa.WaveObject.from_wave_file(self.sound_path)
            wave_obj.play()
            return
        except Exception:
            pass

        # Dernier recours: log
        logger.warning("Aucun backend audio disponible pour jouer le son d'alerte.")

class VideoProcessor:
    """Processeur principal pour traiter les vidéos"""
    
    def __init__(self, video_path: str, output_path: str = None):
        self.video_path = video_path
        self.output_path = output_path or "output_video.mp4"
        self.detector = ObjectDetector()
        self.tracker = MultiObjectTracker()
        self.alert_manager = AlertZoneManager()
        self.held_object_tracker = HeldObjectTracker(proximity_threshold=80)
        self.frame_count = 0
        self.data_log = {
            'total_frames': 0,
            'detections': [],
            'tracks': [],
            'alerts': [],
            'held_objects': {}
        }
        
    def process_video(self):
        """Traite la vidéo complète"""
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            logger.error(f"Impossible d'ouvrir la vidéo: {self.video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        out = cv2.VideoWriter(
            self.output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )
        
        logger.info(f"Traitement vidéo: {width}x{height} @ {fps}fps")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Détection
            detections = self.detector.detect(frame)
            
            # Suivi
            tracks = self.tracker.update(detections, self.frame_count)
            
            # Gestion des alertes de zones
            current_alerts = self.alert_manager.process_tracks(tracks)
            
            # Détection des objets tenus
            held_alerts = self.held_object_tracker.detect_held_objects(tracks)
            current_alerts.extend(held_alerts)
            
            # Visualisation
            output_frame = self._draw_frame(frame, detections, tracks, current_alerts)
            
            # Logging
            self._log_frame_data(detections, tracks, current_alerts)
            
            # Écriture
            out.write(output_frame)
            
            # Affichage
            cv2.imshow('Object Detection and Tracking', output_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        self.data_log['total_frames'] = self.frame_count
        self.data_log['held_objects'] = self.held_object_tracker.get_held_objects_data()
        self._save_logs()
        logger.info(f"Traitement terminé. Vidéo sauvegardée: {self.output_path}")
    
    def _draw_frame(self, frame: np.ndarray, detections: List[Detection], 
                    tracks: Dict[int, Track], alerts: List[Dict]) -> np.ndarray:
        """Dessine les détections, pistes et alertes sur la frame"""
        output = frame.copy()
        
        # Dessiner les zones d'alerte
        for zone_idx, zone in enumerate(self.alert_manager.alert_zones):
            cv2.polylines(output, [zone], True, (0, 255, 255), 2)
            cv2.putText(output, f"Zone {zone_idx}", 
                       tuple(zone[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Dessiner les détections
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(output, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Dessiner les pistes
        for track_id, track in tracks.items():
            # Trajectoire
            pts = np.array(list(track.trajectory), dtype=np.int32)
            if len(pts) > 1:
                color = (255, 0, 0) if track.in_alert_zone else (0, 0, 255)
                cv2.polylines(output, [pts], False, color, 2)
            
            # ID et position actuelle
            x, y = track.current_position
            cv2.circle(output, (x, y), 5, (0, 255, 0), -1)
            status = "ALERTE" if track.in_alert_zone else "OK"
            cv2.putText(output, f"ID:{track.track_id} {status}", 
                       (x+10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Afficher les alertes actuelles
        for idx, alert in enumerate(alerts):
            alert_text = f"ALERTE: {alert['object_type']} - {alert['type']}"
            cv2.putText(output, alert_text, (10, 30 + idx*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Compteurs
        cv2.putText(output, f"Frame: {self.frame_count}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output, f"Objets: {len(tracks)}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output
    
    def _log_frame_data(self, detections: List[Detection], 
                       tracks: Dict[int, Track], alerts: List[Dict]):
        """Enregistre les données de la frame"""
        for det in detections:
            self.data_log['detections'].append({
                'frame': self.frame_count,
                'class': det.class_name,
                'confidence': float(det.confidence),
                'bbox': det.bbox,
                'center': det.center
            })
        
        for track_id, track in tracks.items():
            self.data_log['tracks'].append({
                'frame': self.frame_count,
                'track_id': track.track_id,
                'class': track.class_name,
                'start_point': track.start_point,
                'current_position': track.current_position,
                'trajectory_length': len(track.trajectory),
                'in_alert_zone': track.in_alert_zone
            })
        
        for alert in alerts:
            self.data_log['alerts'].append(alert)
    
    def _save_logs(self):
        """Sauvegarde les logs en JSON"""
        with open('detection_log.json', 'w', encoding='utf-8') as f:
            json.dump(self.data_log, f, indent=2, default=str)
        logger.info("Logs sauvegardés: detection_log.json")

def main():
    """Fonction principale"""
    # À adapter avec votre vidéo
    #video_path = "video.mp4"  # À remplacer par le chemin de votre vidéo
    video_path = "video_track.mp4"
    processor = VideoProcessor(video_path, "output_processed.mp4")
    
    # Définir les zones d'alerte (exemple: rectangle)
    processor.alert_manager.set_rectangle_zone(100, 100, 500, 400)
    #polygone complexe
    """ processor.alert_manager.add_zone([
    (100, 100), (500, 100), (550, 400), (100, 400)
    ])"""
    
    # Traiter la vidéo
    processor.process_video()

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Configurateur interactif de zones d'alerte
Permet de dessiner les zones sur une frame vidéo
"""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ZoneConfigurator:
    """Outil pour configurer les zones d'alerte visuellement"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.zones: List[List[Tuple[int, int]]] = []
        self.current_zone: List[Tuple[int, int]] = []
        self.frame = None
        self.original_frame = None
        self.zone_names: List[str] = []
        
        # Couleurs pour les zones
        self.colors = [
            (0, 255, 0),     # Vert
            (255, 0, 0),     # Bleu
            (0, 0, 255),     # Rouge
            (0, 255, 255),   # Jaune
            (255, 0, 255),   # Magenta
        ]
    
    def load_first_frame(self) -> bool:
        """Charge la première frame de la vidéo"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            logger.error(f"Impossible d'ouvrir: {self.video_path}")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            logger.error("Impossible de lire la première frame")
            return False
        
        self.original_frame = frame.copy()
        self.frame = frame.copy()
        logger.info(f"Frame chargée: {frame.shape}")
        return True
    
    def mouse_callback(self, event, x, y, flags, param):
        """Callback pour les événements souris"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_zone.append((x, y))
            logger.info(f"Point ajouté: ({x}, {y})")
            self.redraw()
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Annuler dernier point
            if self.current_zone:
                self.current_zone.pop()
                logger.info("Dernier point annulé")
                self.redraw()
    
    def redraw(self):
        """Redessine la frame avec les zones actuelles"""
        self.frame = self.original_frame.copy()
        
        # Dessiner les zones complétées
        for zone_idx, zone in enumerate(self.zones):
            zone_array = np.array(zone, dtype=np.int32)
            cv2.polylines(self.frame, [zone_array], True, 
                         self.colors[zone_idx % len(self.colors)], 2)
            cv2.putText(self.frame, f"Zone {zone_idx}: {self.zone_names[zone_idx]}", 
                       tuple(zone[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                       self.colors[zone_idx % len(self.colors)], 1)
        
        # Dessiner la zone en cours
        if len(self.current_zone) > 0:
            for point in self.current_zone:
                cv2.circle(self.frame, point, 5, (0, 255, 0), -1)
            
            # Ligne entre les points
            if len(self.current_zone) > 1:
                for i in range(len(self.current_zone) - 1):
                    cv2.line(self.frame, self.current_zone[i], 
                            self.current_zone[i+1], (0, 255, 0), 2)
        
        # Instructions
        self.draw_instructions()
        cv2.imshow("Zone Configuration", self.frame)
    
    def draw_instructions(self):
        """Affiche les instructions à l'écran"""
        instructions = [
            "Instructions:",
            "  Clic Gauche: Ajouter un point",
            "  Clic Droit: Annuler dernier point",
            "  'f': Finaliser la zone actuelle",
            "  'c': Annuler la zone actuelle",
            "  's': Sauvegarder et quitter",
            "  'q': Quitter sans sauvegarder"
        ]
        
        for idx, text in enumerate(instructions):
            cv2.putText(self.frame, text, (10, 30 + idx*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def finalize_current_zone(self) -> bool:
        """Finalise la zone actuellement dessinée"""
        if len(self.current_zone) < 3:
            logger.warning("Une zone doit avoir au moins 3 points")
            return False
        
        zone_name = input(f"Nom de la zone {len(self.zones)}: ").strip()
        if not zone_name:
            zone_name = f"Zone {len(self.zones)}"
        
        self.zones.append(self.current_zone.copy())
        self.zone_names.append(zone_name)
        self.current_zone = []
        logger.info(f"Zone finalisée: {zone_name}")
        self.redraw()
        return True
    
    def cancel_current_zone(self):
        """Annule la zone actuellement dessinée"""
        self.current_zone = []
        logger.info("Zone annulée")
        self.redraw()
    
    def run(self):
        """Lance le configurateur interactif"""
        print("""
╔════════════════════════════════════════════════════════════╗
║        Configurateur de Zones d'Alerte Interactif         ║
╚════════════════════════════════════════════════════════════╝
        """)
        
        if not self.load_first_frame():
            return False
        
        cv2.namedWindow("Zone Configuration")
        cv2.setMouseCallback("Zone Configuration", self.mouse_callback)
        
        self.redraw()
        
        print("""
Cliquez sur l'image pour ajouter des points:
  - Clic GAUCHE: Ajouter un point
  - Clic DROIT: Annuler le dernier point
  - 'f': Finaliser cette zone
  - 'c': Annuler cette zone
  - 's': Sauvegarder et quitter
  - 'q': Quitter sans sauvegarder
        """)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('f'):
                self.finalize_current_zone()
            
            elif key == ord('c'):
                self.cancel_current_zone()
            
            elif key == ord('s'):
                cv2.destroyAllWindows()
                return self.save_zones()
            
            elif key == ord('q'):
                cv2.destroyAllWindows()
                print("Configuration annulée")
                return False
        
        return False
    
    def save_zones(self) -> bool:
        """Sauvegarde les zones en JSON"""
        config = {
            "zones": [
                {
                    "id": idx,
                    "name": self.zone_names[idx],
                    "type": "polygon",
                    "points": zone
                }
                for idx, zone in enumerate(self.zones)
            ],
            "global": {
                "show_zones": True,
                "zone_color_rgb": [0, 255, 255],
                "zone_thickness": 2
            }
        }
        
        # Sauvegarder
        config_dir = Path("config")
        config_dir.mkdir(exist_ok=True)
        config_file = config_dir / "zones_config.json"
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Configuration sauvegardée: {config_file}")
        print(f"\n✅ {len(self.zones)} zone(s) configurée(s)")
        print(f"   Fichier: {config_file}\n")
        
        return True


def main():
    """Fonction principale"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Configurateur interactif de zones d'alerte"
    )
    parser.add_argument(
        "video",
        nargs="?",
        default="videos/video.mp4",
        help="Chemin vers la vidéo"
    )
    
    args = parser.parse_args()
    
    # Vérifier que la vidéo existe
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ Fichier non trouvé: {args.video}")
        print(f"\nUtilisation:")
        print(f"  python zone_configurator.py videos/video.mp4")
        return False
    
    configurator = ZoneConfigurator(str(video_path))
    success = configurator.run()
    
    if success:
        print("Configuration complétée avec succès!")
        print("\nProchaine étape: python main.py")
    
    return success


if __name__ == "__main__":
    success = main()
    import sys
    sys.exit(0 if success else 1)
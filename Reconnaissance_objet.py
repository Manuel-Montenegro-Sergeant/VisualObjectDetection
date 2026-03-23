#Importation de la bibliothèque OpenCV et YOLO

import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt") #Chargement du modèle YOLOv8n 

# Menu de démarrage (uniquement terminal)
print("=== Menu de détection d'objets ===")
print("Tapez le nom de l'objet à détecter (ex: person, bottle, hat...)")
print("Ou tapez 'all' pour détecter tout.\n")

classes = list(model.names.values()) # Récupère la liste d'entité que le modèle connait
print("Objets disponibles (extrait) :") 
for i, cls in enumerate(classes[:20]): 
    print(f"{i} - {cls}") # Affiche le numéro associé à chaque entité si on préfère utiliser un numéro

choix = input("\nVotre choix (nom ou numéro, ou 'all') : ").strip().lower() # Possibilité de mettre juste le numéro de l'entité à détecté

# Initialisation de la liste d'objets à détecter
objets_cibles = []

if choix == "all":
    objets_cibles = ["all"]
elif choix.isdigit():
    index = int(choix) # Conversion du chiffre en entier
    if 0 <= index < len(classes): # Vérifie si le numéro est valide
        objets_cibles = [classes[index].lower()] # Convertie le chiffre en sa classe (entité) associé
else:
    objets_cibles = [choix] # Si l'utilisateur met le nom directement alors on met sa classe associé

print(f"\nDétection en cours (objets choisis : {', '.join(objets_cibles)})")
print("Appuyez sur 'c' pour changer de caméra, 'a' pour changer/ajouter un objet, 'q' pour quitter.\n")

camera_index = 0 # Numéro de la caméra utilisé, 0 étant celle par défaut avec possibilité de changer le numéro si une autre caméra est ajoutée
cap = cv2.VideoCapture(camera_index) # Ouverture de la caméra

while True: 
    ret, frame = cap.read() 
    if not ret:
        break

    results = model(frame, verbose=False) # Retourne sur l'interface utilisateur les rectangles et classes détecté. False mit pour éviter d'emcombrer l'interface
    annotated_frame = frame.copy()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0]) 
            label = model.names[cls].lower()

            if "all" in objets_cibles or label in objets_cibles: 
                x1, y1, x2, y2 = box.xyxy[0].int().tolist() # Récupère les coordonnée du rectangle
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2) # Dessine un rectangle autours de l'entité avec une couleur verte
                cv2.putText(annotated_frame, label, (x1, y1 - 10), # Ajoute le nom de l'entité détecté en haut à gauche du rectangle
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2) # Police d'écriture du nom de l'entité avec un taille de 0.9 et une couleur verte et 2 d'épaisseur

    cv2.imshow("YOLO Object Detection", annotated_frame) # Ouverture de l'affichage de la caméra 

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break 
    elif key == ord('c'): 
        cap.release() 
        camera_index = (camera_index + 1) % 2 
        cap = cv2.VideoCapture(camera_index) 
        print(f"Changement vers la caméra {camera_index}")
    elif key == ord('a'): 
        print("\n=== Modification des objets à détecter ===")
        print("Tapez un nouvel objet à détecter, ou plusieurs séparés par des virgules.")
        print("Tapez 'all' pour tout détecter, ou 'clear' pour réinitialiser.\n")
        nouveau_choix = input("Nouveaux objets : ").strip().lower()

        if nouveau_choix == "all":  
            objets_cibles = ["all"] 
        elif nouveau_choix == "clear": 
            objets_cibles = [] 
        else:
            nouveaux = [obj.strip() for obj in nouveau_choix.split(",")] # Sépare chaque choix afin d'avoir chaque entité affiché 
            if "all" in objets_cibles:  
                objets_cibles = nouveaux 
            else: 
                objets_cibles.extend(nouveaux) 
        print(f"Objets maintenant détectés : {', '.join(objets_cibles)}") # affiche à l'utilisateur la liste actuellement détecté

cap.release() 
cv2.destroyAllWindows() 

# Précision important: La liste d'objet n'est qu'un exemple et ne contient pas tous les objets que le modèle peut détecter.
# Pour une liste complète, il est conseillé de consulter la documentation du modèle YOLO utilisé.
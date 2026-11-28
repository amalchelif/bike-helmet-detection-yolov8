# 🪖 Bike Helmet Detection — Surveillance Automatisée du Port du Casque

Application de vision par ordinateur en temps réel permettant de détecter automatiquement le port du casque chez les usagers de deux-roues (motos et vélos) afin d'améliorer la sécurité routière et d'automatiser le contrôle d'infractions.

---

## 📋 Aperçu du Projet

Ce projet repose sur un modèle **YOLOv8 Nano (`yolov8n`)** spécialisé par *Transfer Learning* pour classifier en temps réel la région céphalique des conducteurs selon deux états :
* **`With Helmet` (Classe 0)** : Usager en règle (encadré en **vert** `#00E676`).
* **`Without Helmet` (Classe 1)** : Usager en infraction (encadré en **rouge** `#FF1744`).

L'application est déployée via une interface web interactive développée avec **Streamlit** et **OpenCV**, offrant un comptage instantané et un réglage dynamique du seuil de confiance.

---

## ✨ Fonctionnalités Principales

* **🖼️ Analyse d'Images :** Upload d'images (`JPG`, `JPEG`, `PNG`) avec affichage comparatif côte à côte (originale vs. détectée).
* **🎥 Analyse Vidéo :** Traitement fluide de fichiers vidéo (`MP4`, `AVI`, `MOV`) image par image avec mise à jour des compteurs en direct.
* **📷 Webcam en Direct :**
  * **Suivi en temps réel (Live Tracking) :** Flux vidéo continu avec détection dynamique et suivi des mouvements.
  * **Capture Photo Instantanée :** Prise de vue directe depuis la caméra avec diagnostic immédiat.
* **🎚️ Seuil de Confiance Ajustable :** Curseur interactif (`0.10` à `1.00`) pour adapter la sensibilité du modèle selon l'éclairage et la distance.
* **📊 Tableau de Bord Statistique :** Compteurs en temps réel du nombre d'usagers conformes et en infraction.

---

## 🛠️ Stack Technique

* **Langage :** Python 3.11
* **Deep Learning & Détection :** Ultralytics YOLOv8, PyTorch
* **Traitement d'Image & Vidéo :** OpenCV (`cv2`), NumPy, Pillow (PIL)
* **Interface Utilisateur :** Streamlit
* **Entraînement & Dataset :** Google Colab (GPU), Roboflow Universe

---

## 📊 Entraînement & Performances du Modèle

Le modèle a été entraîné sur un jeu de données labellisé (*Bike Helmet Detection Dataset*) pendant **25 époques** et évalué sur un ensemble de validation de **126 images (299 instances)** :

| Métrique | Valeur |
| :--- | :--- |
| **Architecture** | YOLOv8 Nano (`yolov8n.pt`) |
| **Époques** | 25 |
| **mAP@50** | **48.3 %** |
| **Précision (Precision)** | **51.2 %** |
| **Rappel (Recall)** | **51.4 %** |
| **mAP@50-95** | **19.2 %** |

---

## 📂 Structure du Projet

```text
bike_helmet_detection_app/
├── app.py              # Application principale Streamlit & pipeline OpenCV
├── best.pt             # Poids du modèle YOLOv8 fine-tuné
└── README.md           # Documentation du projet
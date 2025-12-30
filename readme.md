
## Ce que le projet attend vraiment (au-delà du texte)
Les enseignants évaluent 3 choses :

Fonctionnalité
→ Le code DOIT s’exécuter, produire des images cohérentes, et passer les tests unitaires.

Structure & rigueur
→ Respect strict des fonctions imposées, des entrées/sorties, des dictionnaires.
→ Pas de bidouillage hors cadre.

Compréhension
→ Le rapport doit montrer que vous comprenez la géométrie, l’optique et l’algorithmique, pas juste que “ça marche”.

## Ordre de travail
### Étape 1 — Fondations géométriques
Fonctions à implémenter et tester
1. normalize
2. create_Ray
3. rayAt
4. create_Sphere
5. create_Plan
6. get_Normal
7. intersect_Sphere
8. intersect_Plan
Tous les tests unitaires passent à 100%
### Étape 2 — Intersection scène + ray tracing minimal
Fonctions clés :

``intersect_Scene``
``trace_ray`` (version ambiante uniquement)

__Résultat attendu__ :

Une image plate, sans lumière réaliste
Mais avec formes correctement visibles

👉 Si les objets sont déformés ou “fantômes” → bug d’intersection.
### Étape 3 — Modèle d’éclairage Lambertien
Ajouts :

* Couleurs ambient et diffuse

* Source lumineuse Light

* Fonction eclairage (Lambert)

Résultat :

* Volumes lisibles

* Orientation lumière correcte

* Ombres ABSENTES (normal à ce stade)
### Étape 4 — Blinn-Phong (spéculaire)
Ajouts :

* speculaire

* materialShininess

* Terme spéculaire dans eclairage

Résultat :

* Points brillants cohérents

* Sensibilité à la position caméra

👉 Si tout brille partout → mauvais produit scalaire.

### Étape 5 — Ombres
Fonction :

* ``Is_in_Shadow``

Points critiques :

* Décalage acne_eps obligatoire

* Ne jamais tester l’objet lui-même

* Tester avant l’éclairage

Résultat :

* Ombres nettes

* Pas de “taches d’acné”

### Étape 6 — Réflexions
Ajouts :
``reflection``
``reflected_ray``
``compute_reflection``

Profondeur max de récursion (ex: 3 ou 5)

Résultat :
* Reflets visibles
* Pas de boucle infinie
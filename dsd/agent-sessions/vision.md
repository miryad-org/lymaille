# Solution Design: Images dans les messages de l'utilisateur

## Résumé

Un message de l'utilisateur porte des images en plus du texte. La librairie les transmet à un modèle qui les voit, les conserve avec la session dans des
bornes, et en tient compte au rejeu et au compactage. Demandé par l'hôte `vanyline` (collage d'une capture dans le chat).

Source: user instruction, 2026-12-27

## Périmètre et non-objectifs

Couvert : images PNG, JPEG et WebP jointes à un message de l'utilisateur ; déclaration d'un modèle qui voit ; persistance, rejeu, compactage.

Hors périmètre : images produites par le modèle ; images rendues par un outil ou un serveur MCP ; audio, vidéo, PDF ; redimensionnement (l'hôte borne).

## Exigences fonctionnelles

- **FR-1 - MUST:** L'hôte soumet un tour avec un texte et zéro ou plusieurs images. Les API à texte seul restent et ne changent pas de sens.
- **FR-2 - MUST:** Un profil de modèle dit s'il voit les images ; sans déclaration, il ne les voit pas.
- **FR-3 - MUST:** Soumettre une image à un modèle qui ne voit pas est refusé avant tout appel, par une erreur à identifiant stable. Rien n'est écarté en
  silence.
- **FR-4 - MUST:** Chaque image est bornée en taille (4 Mio) ; un dépassement est refusé à la soumission. Leur nombre n'est pas borné : c'est la place
  dans le contexte qui limite.
- **FR-5 - MUST:** Un état de session écrit sans image se relit ; un état sans image s'écrit comme aujourd'hui, octet pour octet.
- **FR-6 - MUST:** Au rejeu vers un modèle qui ne voit pas (changement de profil), chaque image est remplacée par une mention textuelle fixe.
- **FR-7 - MUST:** Le compactage, le résumé et le titre ne reçoivent que la mention textuelle ; seules les images des derniers tours sont renvoyées au
  modèle.
- **FR-8 - MUST:** Aucune erreur, trace ni événement ne porte les octets d'une image.

## Décisions

- **DEC-1 - Les octets vivent hors de l'état de session**
    - **Context:** l'état est réécrit au fil des tours ; des images en base64 dans l'état le feraient grossir à chaque écriture.
    - **Decision:** le message porte une référence (identifiant, type, taille) ; l'hôte fournit un port qui range et relit les octets. La librairie ne
      les lit qu'au moment de construire la requête.
    - **Alternatives:** octets en ligne dans le message (plus simple, aucun port ; état de session et sauvegardes gonflés).
    - **Source:** user instruction, 2026-12-27
- **DEC-2 - Un champ de plus sur `Message::User`**
    - **Decision:** `images`, vide par défaut et omis à l'écriture quand il est vide.
    - **Consequences:** rupture de compilation pour un hôte qui construit ou déstructure la variante sans `..` : version mineure (0.8.0).
    - **Source:** ASSUMPTION : proposition de Claude, 2026-12-27
- **DEC-3 - Refuser plutôt qu'écarter** : voir `FR-3`. **Source:** ASSUMPTION : proposition de Claude, 2026-12-27

## Questions ouvertes

- **OI-1:** Soldée le 2026-12-27 : références et port (`DEC-1`).
- **OI-2:** La taille est bornée et pas le nombre (user instruction, 2026-12-27). Reste : pendant combien de tours une image est renvoyée au modèle
  avant d'être remplacée par sa mention. Proposition : 2 tours. **TBD.**
- **OI-3:** Coût d'une image dans l'estimation des jetons : forfait par image, ou calcul par le fournisseur ? **TBD.**
- **OI-4:** Un sous-agent délégué reçoit-il les images de la tâche ? Proposition : non, dans un premier temps. **TBD.**

## Acceptation

- **AC-1:** Un tour avec une image envoie au fournisseur une partie image et le texte.
- **AC-2:** Le même tour avec un profil sans vision est refusé sans appel.
- **AC-3:** Une session d'avant ce changement se restaure et se réécrit à l'identique.
- **AC-4:** Après compactage, aucune requête ne porte les images résumées.

## Aval

`miryad-core` : port des octets sur sa base, profil, soumission dans les sessions interactives. `vanyline` : collage et dépôt dans la zone de saisie,
avertissement quand le modèle ne voit pas (`dsd/app/assistant-context.md#FR-7`).

## Références

- `session.md`, `context-window.md`, `agents.md`.

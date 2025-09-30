from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import os
import json
import sqlite3
from datetime import datetime, timedelta
import secrets
import requests
import logging
from werkzeug.utils import secure_filename

# Configuration de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'waveai-ultimate-2024-secret')

# Configuration de base de données
DATABASE = 'waveai_users.db'
UPLOAD_FOLDER = 'uploads'
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

class AISystemManager:
    """Gestionnaire central pour toutes les APIs d'IA"""
    
    def __init__(self):
        self.openai_api_key = None
        self.anthropic_api_key = None
        self.llama_api_key = None
        
    def configure_openai(self, api_key):
        """Configure OpenAI API"""
        try:
            self.openai_api_key = api_key
            # Test de connexion simple
            headers = {
                'Authorization': f'Bearer {api_key}',
                'Content-Type': 'application/json'
            }
            response = requests.get('https://api.openai.com/v1/models', headers=headers, timeout=10)
            if response.status_code == 200:
                logger.info("OpenAI API connectée avec succès")
                return True
            else:
                logger.error(f"Échec connexion OpenAI: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Erreur configuration OpenAI: {e}")
            return False
    
    def configure_anthropic(self, api_key):
        """Configure Anthropic API"""
        try:
            self.anthropic_api_key = api_key
            # Test de connexion simple
            headers = {
                'x-api-key': api_key,
                'Content-Type': 'application/json',
                'anthropic-version': '2023-06-01'
            }
            
            data = {
                'model': 'claude-3-haiku-20240307',
                'max_tokens': 10,
                'messages': [{'role': 'user', 'content': 'Test'}]
            }
            
            response = requests.post(
                'https://api.anthropic.com/v1/messages',
                headers=headers,
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                logger.info("Anthropic API connectée avec succès")
                return True
            else:
                logger.error(f"Échec connexion Anthropic: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Erreur configuration Anthropic: {e}")
            return False
    
    def configure_llama(self, api_key):
        """Configure Llama API (via Hugging Face)"""
        try:
            self.llama_api_key = api_key
            # Test de connexion simple
            headers = {
                'Authorization': f'Bearer {api_key}',
                'Content-Type': 'application/json'
            }
            
            # Test avec un modèle simple
            response = requests.get(
                'https://huggingface.co/api/whoami',
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                logger.info("Llama API (Hugging Face) connectée avec succès")
                return True
            else:
                logger.error(f"Échec connexion Llama: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Erreur configuration Llama: {e}")
            return False
    
    def get_ai_response(self, message, agent_name="Assistant", provider_preference="auto"):
        """
        Obtient une réponse IA avec système de fallback intelligent
        """
        logger.info(f"Demande IA pour agent {agent_name} avec préférence {provider_preference}")
        
        # Personnalisation par agent
        agent_prompts = {
            "Alex": "Tu es Alex, assistant productivité. Aide avec emails, tâches, organisation. Réponds de manière concise et pratique.",
            "Lina": "Tu es Lina, experte LinkedIn. Aide avec networking, profil, posts professionnels. Sois professionnel et engageant.",
            "Marco": "Tu es Marco, expert réseaux sociaux. Aide avec contenu, stratégie social media. Sois créatif et tendance.",
            "Sofia": "Tu es Sofia, assistante calendrier. Aide avec planning, rendez-vous, gestion du temps. Sois organisée et précise.",
            "Kai": "Tu es Kai, assistant conversationnel polyvalent. Aide avec tout type de question. Sois amical et informatif."
        }
        
        system_prompt = agent_prompts.get(agent_name, agent_prompts["Kai"])
        full_message = f"{system_prompt}\n\nUtilisateur: {message}"
        
        # Tentative avec l'API préférée
        if provider_preference == "openai" and self.openai_api_key:
            response = self._try_openai(full_message)
            if response:
                return response
        
        elif provider_preference == "anthropic" and self.anthropic_api_key:
            response = self._try_anthropic(full_message)
            if response:
                return response
        
        elif provider_preference == "llama" and self.llama_api_key:
            response = self._try_llama(full_message)
            if response:
                return response
        
        # Système de fallback automatique
        logger.info("Tentative de fallback automatique...")
        
        # 1. Essayer OpenAI
        if self.openai_api_key:
            response = self._try_openai(full_message)
            if response:
                return response
        
        # 2. Essayer Anthropic
        if self.anthropic_api_key:
            response = self._try_anthropic(full_message)
            if response:
                return response
        
        # 3. Essayer Llama
        if self.llama_api_key:
            response = self._try_llama(full_message)
            if response:
                return response
        
        # 4. Fallback vers IA hors ligne améliorée
        return self._try_offline(message, agent_name)
    
    def _try_openai(self, message):
        """Tentative avec OpenAI API"""
        try:
            headers = {
                'Authorization': f'Bearer {self.openai_api_key}',
                'Content-Type': 'application/json'
            }
            
            data = {
                'model': 'gpt-3.5-turbo',
                'messages': [
                    {'role': 'user', 'content': message}
                ],
                'max_tokens': 500,
                'temperature': 0.7
            }
            
            response = requests.post(
                'https://api.openai.com/v1/chat/completions',
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info("Réponse OpenAI obtenue avec succès")
                return result['choices'][0]['message']['content']
            else:
                logger.error(f"Erreur OpenAI: {response.status_code}")
                return None
                
        except Exception as e:
            logger.error(f"Échec OpenAI: {e}")
            return None
    
    def _try_anthropic(self, message):
        """Tentative avec Anthropic API"""
        try:
            headers = {
                'x-api-key': self.anthropic_api_key,
                'Content-Type': 'application/json',
                'anthropic-version': '2023-06-01'
            }
            
            data = {
                'model': 'claude-3-haiku-20240307',
                'max_tokens': 500,
                'messages': [{'role': 'user', 'content': message}]
            }
            
            response = requests.post(
                'https://api.anthropic.com/v1/messages',
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info("Réponse Anthropic obtenue avec succès")
                return result['content'][0]['text']
            else:
                logger.error(f"Erreur Anthropic: {response.status_code}")
                return None
            
        except Exception as e:
            logger.error(f"Échec Anthropic: {e}")
            return None
    
    def _try_llama(self, message):
        """Tentative avec Llama API via Hugging Face"""
        try:
            headers = {
                'Authorization': f'Bearer {self.llama_api_key}',
                'Content-Type': 'application/json'
            }
            
            data = {
                'inputs': message,
                'parameters': {
                    'max_new_tokens': 300,
                    'temperature': 0.7,
                    'return_full_text': False
                }
            }
            
            # Utilisation d'un modèle Llama disponible publiquement
            response = requests.post(
                'https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium',
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info("Réponse Llama obtenue avec succès")
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', '').strip()
                return str(result)
            else:
                logger.error(f"Erreur Llama: {response.status_code}")
                return None
            
        except Exception as e:
            logger.error(f"Échec Llama: {e}")
            return None
    
    def _try_offline(self, message, agent_name):
        """IA hors ligne avec réponses préfabriquées intelligentes"""
        
        # Réponses intelligentes par agent
        smart_responses = {
            "Alex": {
                "email": "Je peux vous aider à organiser vos emails. Voulez-vous que je vous aide à rédiger, classer ou gérer vos messages ?",
                "tâche": "Pour mieux organiser vos tâches, je recommande la méthode GTD. Quelles sont vos priorités aujourd'hui ?",
                "productivité": "Voici quelques astuces productivité : 1) Technique Pomodoro, 2) Matrice d'Eisenhower, 3) Time-blocking. Laquelle vous intéresse ?",
                "organisation": "L'organisation efficace repose sur 3 piliers : priorisation, planification et exécution. Sur quoi voulez-vous vous concentrer ?",
                "default": "En tant qu'assistant productivité, je peux vous aider avec l'organisation, la gestion du temps et l'optimisation de votre workflow."
            },
            "Lina": {
                "linkedin": "Pour optimiser votre profil LinkedIn, concentrez-vous sur : 1) Un titre accrocheur, 2) Un résumé convaincant, 3) Des recommandations.",
                "réseau": "Le networking efficace repose sur l'authenticité. Participez aux discussions, partagez du contenu pertinent et aidez les autres.",
                "profil": "Un profil LinkedIn réussi raconte votre histoire professionnelle. Quels sont vos objectifs de carrière ?",
                "carrière": "Pour développer votre carrière, identifiez vos compétences clés, définissez vos objectifs et créez un plan d'action concret.",
                "default": "Je suis là pour vous aider avec votre présence professionnelle sur LinkedIn et votre stratégie de networking."
            },
            "Marco": {
                "social": "Pour les réseaux sociaux, la cohérence est clé : posting régulier, engagement authentique, contenu de valeur.",
                "contenu": "Le bon contenu raconte une histoire. Quel message voulez-vous transmettre à votre audience ?",
                "stratégie": "Une stratégie social media efficace : 1) Définir votre audience, 2) Créer un calendrier, 3) Analyser les performances.",
                "marketing": "Le marketing digital repose sur la connaissance de votre audience et la création de contenu qui résonne avec elle.",
                "default": "Je vous aide à développer votre présence sur les réseaux sociaux avec des stratégies adaptées à vos objectifs."
            },
            "Sofia": {
                "calendrier": "Pour optimiser votre planning, essayez le time-blocking : assignez des créneaux spécifiques à chaque type d'activité.",
                "rendez-vous": "Je peux vous aider à organiser vos rendez-vous. Voulez-vous planifier, reprogrammer ou optimiser votre agenda ?",
                "planning": "Un bon planning équilibre travail important, urgent et temps personnel. Quelles sont vos priorités cette semaine ?",
                "temps": "La gestion du temps efficace commence par identifier vos priorités et éliminer les distractions non essentielles.",
                "default": "Je gère votre temps comme un chef d'orchestre. Comment puis-je optimiser votre agenda aujourd'hui ?"
            },
            "Kai": {
                "aide": "Je suis là pour vous aider ! Décrivez-moi votre besoin et je ferai de mon mieux pour vous accompagner.",
                "question": "C'est une excellente question ! Laissez-moi vous donner une réponse détaillée basée sur mes connaissances.",
                "conseil": "Voici mon conseil : analysez la situation, pesez les options et choisissez l'approche qui correspond le mieux à vos valeurs.",
                "default": "Je suis votre assistant polyvalent ! Je peux vous aider avec diverses questions et tâches. Que puis-je faire pour vous ?"
            }
        }
        
        # Analyse du message pour réponse contextuelle
        message_lower = message.lower()
        agent_responses = smart_responses.get(agent_name, smart_responses["Kai"])
        
        # Recherche de mots-clés
        for keyword, response in agent_responses.items():
            if keyword in message_lower:
                return response
        
        # Réponse par défaut de l'agent
        return agent_responses.get("default", 
            f"Je suis {agent_name}, votre assistant IA. Comment puis-je vous aider aujourd'hui ?")

# Instance globale du gestionnaire IA
ai_manager = AISystemManager()

def init_db():
    """Initialise la base de données"""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    # Table des utilisateurs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        )
    ''')
    
    # Table des sessions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            session_token TEXT UNIQUE,
            expires_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Table des configurations API par utilisateur
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_api_configs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            provider TEXT NOT NULL,
            api_key TEXT,
            is_active BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            UNIQUE(user_id, provider)
        )
    ''')
    
    # Table des conversations
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            agent_name TEXT,
            message TEXT,
            response TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

def get_user_api_configs(user_id):
    """Récupère les configurations API d'un utilisateur"""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT provider, api_key FROM user_api_configs 
        WHERE user_id = ? AND is_active = 1
    ''', (user_id,))
    
    configs = {}
    for row in cursor.fetchall():
        configs[row[0]] = row[1]
    
    conn.close()
    return configs

def save_user_api_config(user_id, provider, api_key):
    """Sauvegarde une configuration API utilisateur"""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT OR REPLACE INTO user_api_configs (user_id, provider, api_key, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
    ''', (user_id, provider, api_key))
    
    conn.commit()
    conn.close()

def configure_user_ai_apis(user_id):
    """Configure les APIs IA pour un utilisateur spécifique"""
    configs = get_user_api_configs(user_id)
    logger.info(f"Configuration des APIs pour utilisateur {user_id}: {list(configs.keys())}")
    
    # Configurer chaque API disponible
    if 'openai' in configs and configs['openai']:
        ai_manager.configure_openai(configs['openai'])
    
    if 'anthropic' in configs and configs['anthropic']:
        ai_manager.configure_anthropic(configs['anthropic'])
    
    if 'llama' in configs and configs['llama']:
        ai_manager.configure_llama(configs['llama'])

@app.before_request
def before_request():
    """Configuration avant chaque requête"""
    if 'user_id' in session:
        configure_user_ai_apis(session['user_id'])

@app.route('/')
def index():
    """Page d'accueil"""
    if 'user_id' not in session:
        return render_template('index.html')
    return redirect(url_for('chat'))

@app.route('/chat')
def chat():
    """Interface de chat principale"""
    if 'user_id' not in session:
        return redirect(url_for('index'))
    
    # Charger l'historique récent
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT agent_name, message, response, timestamp 
        FROM conversations 
        WHERE user_id = ? 
        ORDER BY timestamp DESC 
        LIMIT 20
    ''', (session['user_id'],))
    
    history = cursor.fetchall()
    conn.close()
    
    return render_template('chat.html', history=history[::-1])  # Inverser pour ordre chronologique

@app.route('/settings')
def settings():
    """Page de configuration"""
    if 'user_id' not in session:
        return redirect(url_for('index'))
    
    # Charger les configurations existantes
    configs = get_user_api_configs(session['user_id'])
    return render_template('settings.html', configs=configs)

@app.route('/api/send_message', methods=['POST'])
def send_message():
    """Endpoint pour envoyer un message aux agents"""
    if 'user_id' not in session:
        return jsonify({'error': 'Non authentifié'}), 401
    
    try:
        data = request.json
        message = data.get('message', '').strip()
        agent = data.get('agent', 'Kai')
        provider = data.get('provider', 'auto')
        
        if not message:
            return jsonify({'error': 'Message vide'}), 400
        
        logger.info(f"Message reçu pour agent {agent}: {message[:50]}...")
        
        # S'assurer que les APIs sont configurées pour cet utilisateur
        configure_user_ai_apis(session['user_id'])
        
        # Obtenir la réponse de l'IA
        response = ai_manager.get_ai_response(message, agent, provider)
        
        if not response:
            response = f"Désolé, je rencontre des difficultés techniques. En tant que {agent}, je reste à votre disposition pour vous aider dès que possible."
        
        # Sauvegarder la conversation
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO conversations (user_id, agent_name, message, response)
            VALUES (?, ?, ?, ?)
        ''', (session['user_id'], agent, message, response))
        conn.commit()
        conn.close()
        
        logger.info(f"Réponse générée pour {agent}: {len(response)} caractères")
        
        return jsonify({
            'response': response,
            'agent': agent,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Erreur send_message: {e}")
        return jsonify({'error': 'Erreur serveur'}), 500

@app.route('/api/upload_document', methods=['POST'])
def upload_document():
    """Endpoint pour l'upload de documents (simplifié)"""
    if 'user_id' not in session:
        return jsonify({'error': 'Non authentifié'}), 401
    
    try:
        if 'document' not in request.files:
            return jsonify({'error': 'Fichier manquant'}), 400
        
        file = request.files['document']
        if file.filename == '':
            return jsonify({'error': 'Aucun fichier sélectionné'}), 400
        
        # Vérifier l'extension
        allowed_extensions = {'txt', 'md'}
        if not ('.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
            return jsonify({'error': 'Seuls les fichiers TXT et MD sont supportés pour le moment'}), 400
        
        # Lire le contenu directement
        content = file.read().decode('utf-8', errors='ignore')[:5000]  # Limiter à 5000 caractères
        
        return jsonify({
            'filename': file.filename,
            'content': content,
            'message': f'Document "{file.filename}" analysé avec succès'
        })
        
    except Exception as e:
        logger.error(f"Erreur upload document: {e}")
        return jsonify({'error': 'Erreur d\'upload'}), 500

@app.route('/api/save_api_config', methods=['POST'])
def save_api_config():
    """Sauvegarde la configuration API"""
    if 'user_id' not in session:
        return jsonify({'error': 'Non authentifié'}), 401
    
    try:
        data = request.json
        provider = data.get('provider')
        api_key = data.get('api_key', '').strip()
        
        if not provider or provider not in ['openai', 'anthropic', 'llama']:
            return jsonify({'error': 'Provider invalide'}), 400
        
        # Valider la clé API selon le provider
        is_valid = False
        if provider == 'openai' and api_key:
            is_valid = ai_manager.configure_openai(api_key)
        elif provider == 'anthropic' and api_key:
            is_valid = ai_manager.configure_anthropic(api_key)
        elif provider == 'llama' and api_key:
            is_valid = ai_manager.configure_llama(api_key)
        
        if api_key and not is_valid:
            return jsonify({'error': f'Clé API {provider} invalide'}), 400
        
        # Sauvegarder la configuration
        if api_key:  # Seulement si la clé n'est pas vide
            save_user_api_config(session['user_id'], provider, api_key)
            logger.info(f"Configuration {provider} sauvegardée pour utilisateur {session['user_id']}")
        
        return jsonify({'success': True, 'message': f'Configuration {provider} sauvegardée'})
        
    except Exception as e:
        logger.error(f"Erreur sauvegarde config: {e}")
        return jsonify({'error': 'Erreur de sauvegarde'}), 500

@app.route('/api/test_api', methods=['POST'])
def test_api():
    """Test d'une configuration API"""
    if 'user_id' not in session:
        return jsonify({'error': 'Non authentifié'}), 401
    
    try:
        data = request.json
        provider = data.get('provider')
        api_key = data.get('api_key', '').strip()
        
        if not provider or not api_key:
            return jsonify({'error': 'Provider et clé API requis'}), 400
        
        # Tester la configuration
        is_valid = False
        if provider == 'openai':
            is_valid = ai_manager.configure_openai(api_key)
        elif provider == 'anthropic':
            is_valid = ai_manager.configure_anthropic(api_key)
        elif provider == 'llama':
            is_valid = ai_manager.configure_llama(api_key)
        
        return jsonify({
            'valid': is_valid,
            'message': f'API {provider} {"valide" if is_valid else "invalide"}'
        })
        
    except Exception as e:
        logger.error(f"Erreur test API: {e}")
        return jsonify({'error': 'Erreur de test'}), 500

@app.route('/api/login', methods=['POST'])
def login():
    """Connexion utilisateur"""
    try:
        data = request.json
        email = data.get('email', '').strip().lower()
        name = data.get('name', '').strip()
        
        if not email:
            return jsonify({'error': 'Email requis'}), 400
        
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        
        # Vérifier ou créer l'utilisateur
        cursor.execute('SELECT id, name FROM users WHERE email = ?', (email,))
        user = cursor.fetchone()
        
        if not user:
            # Créer nouvel utilisateur
            cursor.execute('''
                INSERT INTO users (email, name) VALUES (?, ?)
            ''', (email, name or email.split('@')[0]))
            user_id = cursor.lastrowid
            logger.info(f"Nouvel utilisateur créé: {email}")
        else:
            user_id = user[0]
            # Mettre à jour le nom si fourni
            if name:
                cursor.execute('UPDATE users SET name = ? WHERE id = ?', (name, user_id))
        
        # Créer une session
        session_token = secrets.token_urlsafe(32)
        expires_at = datetime.now() + timedelta(days=30)
        
        cursor.execute('''
            INSERT INTO user_sessions (user_id, session_token, expires_at)
            VALUES (?, ?, ?)
        ''', (user_id, session_token, expires_at))
        
        # Mettre à jour la dernière connexion
        cursor.execute('UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?', (user_id,))
        
        conn.commit()
        conn.close()
        
        # Configurer la session Flask
        session['user_id'] = user_id
        session['email'] = email
        session['name'] = name or email.split('@')[0]
        
        logger.info(f"Utilisateur connecté: {email}")
        
        return jsonify({
            'success': True,
            'message': 'Connexion réussie',
            'redirect': '/chat'
        })
        
    except Exception as e:
        logger.error(f"Erreur login: {e}")
        return jsonify({'error': 'Erreur de connexion'}), 500

@app.route('/logout')
def logout():
    """Déconnexion"""
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    init_db()
    
    # Démarrage du serveur
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
/**
 * Real-Time Transcription WebSocket Client
 * Displays transcription similar to WhisperLiveKit - all text in one area,
 * with stable text in white and unstable text in gray/italic
 */

class TranscriptionClient {
    constructor() {
        this.ws = null;
        this.mediaStream = null;
        this.audioContext = null;
        this.audioWorkletNode = null;
        this.sessionId = this.generateSessionId();

        // UI elements
        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.statusElement = document.querySelector('.status');
        this.statusText = document.getElementById('statusText');
        this.transcript = document.getElementById('transcript');
        this.errorContainer = document.getElementById('errorContainer');
        this.infoContainer = document.getElementById('infoContainer');

        // Bind event handlers
        this.startBtn.addEventListener('click', () => this.start());
        this.stopBtn.addEventListener('click', () => this.stop());

        this.showInfo('Click "Start Transcription" to begin. Make sure to allow microphone access.');
    }

    generateSessionId() {
        return 'session-' + Date.now() + '-' + Math.random().toString(36).substr(2, 9);
    }

    async start() {
        try {
            this.clearError();
            this.clearInfo();
            this.setStatus('connecting', 'Connecting...');

            // Check if getUserMedia is supported
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                throw new Error('getUserMedia is not supported in this browser. Please use Chrome, Firefox, or Edge with HTTPS/localhost.');
            }

            // Request microphone access
            this.mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: 16000,
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true
                }
            });

            // Create AudioContext
            this.audioContext = new AudioContext({ sampleRate: 16000 });
            const source = this.audioContext.createMediaStreamSource(this.mediaStream);

            // Connect WebSocket
            await this.connectWebSocket();

            // Create ScriptProcessorNode for audio processing
            const bufferSize = 4096;
            const processor = this.audioContext.createScriptProcessor(bufferSize, 1, 1);

            processor.onaudioprocess = (event) => {
                if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                    const inputData = event.inputBuffer.getChannelData(0);
                    // Send as Float32Array
                    this.ws.send(inputData.buffer);
                }
            };

            source.connect(processor);
            processor.connect(this.audioContext.destination);

            this.audioWorkletNode = processor;

            // Update UI
            this.startBtn.disabled = true;
            this.stopBtn.disabled = false;

        } catch (error) {
            console.error('Start error:', error);
            this.showError(`Failed to start: ${error.message}`);
            this.setStatus('disconnected', 'Disconnected');
            await this.cleanup();
        }
    }

    async stop() {
        this.setStatus('disconnected', 'Disconnecting...');
        await this.cleanup();
        this.setStatus('disconnected', 'Disconnected');
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
    }

    async connectWebSocket() {
        return new Promise((resolve, reject) => {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${protocol}//${window.location.host}/v1/live/transcribe`;

            this.ws = new WebSocket(wsUrl);

            this.ws.onopen = () => {
                console.log('WebSocket connected');

                // Send start message
                const startMessage = {
                    type: 'start',
                    session_id: this.sessionId,
                    audio: {
                        encoding: 'pcm_f32le',
                        sample_rate_hz: 16000,
                        channels: 1
                    }
                };

                this.ws.send(JSON.stringify(startMessage));
            };

            this.ws.onmessage = (event) => {
                try {
                    const message = JSON.parse(event.data);
                    this.handleMessage(message);

                    // Resolve on ready message
                    if (message.type === 'ready') {
                        this.setStatus('connected', 'Connected');
                        resolve();
                    }
                } catch (error) {
                    console.error('Message parse error:', error);
                }
            };

            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.showError('WebSocket connection error');
                reject(error);
            };

            this.ws.onclose = () => {
                console.log('WebSocket closed');
                this.setStatus('disconnected', 'Disconnected');
            };

            // Timeout after 5 seconds
            setTimeout(() => {
                if (this.ws.readyState !== WebSocket.OPEN) {
                    reject(new Error('WebSocket connection timeout'));
                }
            }, 5000);
        });
    }

    handleMessage(message) {
        console.log('Received:', message);

        switch (message.type) {
            case 'ready':
                console.log('Session ready:', message.session_id);
                break;

            case 'partial':
                this.updateTranscript(message);
                break;

            case 'final':
                this.updateTranscript(message);
                break;

            case 'error':
                this.showError(`Server error: ${message.message}`);
                break;

            default:
                console.warn('Unknown message type:', message.type);
        }
    }

    updateTranscript(message) {
        // Build the full transcript text - show everything
        // Don't distinguish between stable/unstable - just show all text

        let fullText = '';

        // Add committed text
        if (message.text) {
            fullText = message.text;
        }

        // Add unstable text
        if (message.unstable) {
            if (fullText) {
                fullText += ' ';
            }
            fullText += message.unstable;
        }

        // Log what we're receiving for debugging
        console.log('Transcript update:', {
            committed: message.text,
            unstable: message.unstable,
            fullText: fullText,
            isFinal: message.type === 'final'
        });

        // Update the transcript - show all as normal text
        this.transcript.textContent = fullText;

        // Auto-scroll to bottom
        const container = this.transcript.parentElement;
        container.scrollTop = container.scrollHeight;
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    setStatus(status, text) {
        this.statusElement.className = `status ${status}`;
        this.statusText.textContent = text;
    }

    showError(message) {
        this.errorContainer.innerHTML = `
            <div class="error">
                <strong>Error:</strong> ${message}
            </div>
        `;
    }

    clearError() {
        this.errorContainer.innerHTML = '';
    }

    showInfo(message) {
        this.infoContainer.innerHTML = `
            <div class="info">
                ${message}
            </div>
        `;
    }

    clearInfo() {
        this.infoContainer.innerHTML = '';
    }

    async cleanup() {
        // Close WebSocket
        if (this.ws) {
            this.ws.close();
            this.ws = null;
        }

        // Stop audio processing
        if (this.audioWorkletNode) {
            this.audioWorkletNode.disconnect();
            this.audioWorkletNode = null;
        }

        // Close AudioContext
        if (this.audioContext) {
            await this.audioContext.close();
            this.audioContext = null;
        }

        // Stop media stream
        if (this.mediaStream) {
            this.mediaStream.getTracks().forEach(track => track.stop());
            this.mediaStream = null;
        }

        // Generate new session ID for next session
        this.sessionId = this.generateSessionId();
    }
}

// Initialize client when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    const client = new TranscriptionClient();

    // Handle page unload
    window.addEventListener('beforeunload', () => {
        client.cleanup();
    });
});

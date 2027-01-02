// ============================================
// AVATAR ENGINE — System 1 Reflex Engine (VRM)
// ============================================
// Независимый рендер-модуль: загружает .vrm-аватар в сцену Three.js и оживляет
// его процедурными рефлексами (моргание, дыхание, липсинк, idle-поза, речевой
// слой, реакция «слушаю», саккады глаз). Никакой бизнес-логики: модуль не знает
// про LLM/TTS/чат и одинаково подключается из React, Vue или чистого DOM —
// ему нужен только контейнер-элемент.
//
// Связь с внешним миром:
//  - звук/внимание приходят через инжектируемый AvatarAudioProvider (по
//    умолчанию — «тихая» заглушка, аватар просто живёт в idle);
//  - прогресс/ошибки загрузки уходят в колбэки (UI-оверлеи рисует хост);
//  - размер берётся от контейнера (ResizeObserver), не от window;
//  - dispose() полностью освобождает ресурсы (важно для SPA-навигации и
//    React StrictMode с двойным монтированием эффектов).

import { AvatarViewport } from './avatar-viewport';
import { MouthRig } from './lipsync/rig';
import type { Conversation } from './gestures/leg-playback';
import type { SpeechPosition } from '../../../preload/speech-audio';
import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { VRMLoaderPlugin, VRMUtils, type VRM, type VRMHumanBoneName } from '@pixiv/three-vrm';
import {
  VRMAnimationLoaderPlugin,
  VRMLookAtQuaternionProxy,
  createVRMAnimationClip,
  type VRMAnimation,
} from '@pixiv/three-vrm-animation';

// ============================================
// ПУБЛИЧНЫЕ ТИПЫ
// ============================================

/** Кто сейчас обращается к аватару: голос (VAD/PTT) > чат (фокус в поле) > никто. */
export type UserAttention = 'voice' | 'chat' | 'none';

/**
 * Источник звука и состояния внимания для рефлексов. Хост передаёт его
 * при создании движка. Без провайдера аватар остаётся в режиме покоя.
 */
export interface AvatarAudioProvider {
  /** Источник сообщает, что аватар говорит. */
  isSpeaking(): boolean;
  /** У источника есть звук для анализа, включая паузы между словами. */
  isRealAudio(): boolean;
  /** Позиция TTS на выходе устройства, независима от огибающей System 1. */
  getSpeechPosition?(): SpeechPosition | null;
  /** Time-domain байты анализатора для липсинка, или null до первого звука. */
  getTimeDomainData(): Uint8Array | null;
  /** Состояние «пользователь обращается к аватару» для микрореакции «слушаю». */
  getUserAttention(): UserAttention;
  /** До ответа сохраняем опору, даже если голос пользователя уже стих. */
  isConversationBusy?(): boolean;
  /** Опционально: движок сообщает желаемый fftSize анализатора (CONFIG.audio.fftSize). */
  configureAnalyser?(fftSize: number): void;
}

/** Колбэки жизненного цикла загрузки модели — UI рисует хост-приложение. */
export interface AvatarEngineCallbacks {
  onLoadStart?: () => void;
  /** Процент 0..100 или null, если размер неизвестен. */
  onLoadProgress?: (percent: number | null) => void;
  onLoaded?: () => void;
  onLoadError?: (error: Error) => void;
}

type DeepPartial<T> = {
  [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K];
};

export type AvatarEngineConfig = typeof DEFAULT_CONFIG;
export type AvatarEngineConfigOverrides = DeepPartial<AvatarEngineConfig>;

export interface AvatarBodyLayer {
  readonly weight?: number;
  owns(node: THREE.Object3D): boolean;
  apply(
    time: SpeechPosition | null,
    dt: number,
    camera?: THREE.Camera,
    conversation?: Conversation,
  ): void;
  restore(): void;
  reset(): void;
  dispose(): void;
}

export interface AvatarInteractionLayer {
  readonly active: boolean;
  readonly blocksSteps: boolean;
  owns(node: THREE.Object3D): boolean;
  apply(dt: number, camera: THREE.Camera, gestureWeight?: number): void;
  restore(): void;
  release(): void;
  reset(): void;
}

export interface AvatarEngineOptions extends AvatarEngineCallbacks {
  /** До возврата из requestAnimationFrame можно прочитать кадр и спроецировать
   * суставы показанной позы. Камера и риг передаются только для чтения. */
  onAfterRender?: (
    gl: WebGLRenderingContext | WebGL2RenderingContext,
    camera: THREE.PerspectiveCamera,
    humanoid: VRM['humanoid'],
    renderer: THREE.WebGLRenderer,
    model: THREE.Object3D,
  ) => void;
  /** Пять весов aa/ih/ou/ee/oh либо null для штатной артикуляции. */
  readLipWeights?: (audio: AvatarAudioProvider) => Float32Array | null;
  createBodyLayer?: (human: VRM['humanoid'], model: THREE.Object3D) => AvatarBodyLayer;
  createInteractionLayer?: (
    human: VRM['humanoid'],
    model: THREE.Object3D,
  ) => AvatarInteractionLayer;
  /** Выбор пользователя. null до чтения настроек или у автономного хоста. */
  getAnimationSettings?: () => Readonly<{
    openAniGesturesEnabled: boolean;
    idleAnimationsEnabled: boolean;
  }> | null;
  /** Источник звука/внимания (по умолчанию — тишина). */
  audio?: AvatarAudioProvider;
  /** Точечные переопределения DEFAULT_CONFIG (глубокий merge). */
  config?: AvatarEngineConfigOverrides;
  /** Путь к basis-транскодеру KTX2 (статика хоста). */
  ktx2TranscoderPath?: string;
  /**
   * Прозрачный фон (alpha-канал рендерера + clearColor с alpha 0). Нужен для
   * окна-компаньона, которое живёт прозрачным поверх рабочего стола. По умолчанию
   * false — непрозрачный тёмный фон, как на Home.
   */
  transparent?: boolean;
}

/**
 * Пользовательский transform модели (режим редактирования положения): повороты
 * и равномерный масштаб. Применяется к обёртке-группе НАД моделью, поэтому не
 * конфликтует ни с rotateVRM0, ни с рефлексами (они пишут локальные трансформы
 * костей). Сериализуем как есть — хост сохраняет/восстанавливает между запусками.
 */
export interface AvatarTransform {
  /** Наклон вперёд/назад (pitch), рад. Клампится config.edit.maxPitch. */
  rotationX: number;
  /** Поворот вокруг вертикали (yaw), рад. */
  rotationY: number;
  /**
   * Равномерный визуальный масштаб. Клампится config.edit.minScale..maxScale.
   * Реализован ДОКАТКОЙ КАМЕРЫ (dolly вдоль луча взгляда), а не scale модели:
   * физика spring-костей (волосы/одежда) кэширует мировые длины костей и ломается
   * на масштабированной модели — камера же для неё прозрачна.
   */
  scale: number;
  /**
   * Вертикальное смещение модели, ед. мира (вверх > 0). Позволяет рассмотреть
   * модель в полный рост (камера кадрирует бюст). Клампится config.edit.maxOffsetY.
   */
  offsetY: number;
}

// ============================================
// CONFIG (дефолты; переопределяются через options.config)
// ============================================
export const DEFAULT_CONFIG = {
  blink: {
    minInterval: 2500,
    maxInterval: 5500,
    duration: 150,
    doubleBlinkChance: 0.25,
    // Привязка к речи: моргать чаще во время речи + моргнуть в начале реплики
    // (живее, как витубер). speechCoupling: false → прежнее независимое моргание.
    speechCoupling: true,
    speakingMinInterval: 1400,
    speakingMaxInterval: 3200,
  },

  breathing: {
    frequency: 0.25,
    scaleAmplitude: 0.002,
    rotAmplitude: 0.003,
    shoulderAmplitude: 0.028,
  },

  audio: {
    // Общий выбор для Home и компаньона. 'system1' возвращает липсинк по громкости и яркости.
    lipSync: 'formants' as 'formants' | 'system1',
    fftSize: 256,
    noiseGate: 0.085, // ниже него рот закрывается — выше = чётче разделение слов
    smoothingUp: 0.7, // как быстро рот ОТКРЫВАЕТСЯ (выше = резче на слогах)
    smoothingDown: 0.3, // как быстро ЗАКРЫВАЕТСЯ (выше = меньше «залипает» открытым)
    jawMultiplier: 3.6, // усиление громкости → раскрытие рта (выше = шире амплитуда).
    // Снижен с 4.5: вертикальное раскрытие ('aa') стало чрезмерным и глушило
    // улыбку/боковые формы — горизонтальную выразительность держат веса vowels.
    jawMax: 1.0, // максимум раскрытия 'aa'

    // Для расчёта уровня речи нормируем RMS по текущему пику громкости.
    // Это важно для тихих голосов, у которых даже пики едва достигают noiseGate.
    // Пик растёт мгновенно и спадает по экспоненте. При выключенной AGC
    // используем абсолютный RMS с noiseGate и jawMultiplier. Уровень участвует
    // в речевых движениях и в резервном расчёте раскрытия рта.
    agc: {
      enabled: true,
      // Пол бегущего пика: ниже него пик не опускается, чтобы нормализация не
      // раздувала тишину/шум до «речи» (норм тишины ≈ rms/peakFloor < gateRatio).
      peakFloor: 0.02,
      // Постоянная времени спада пика, с: после переключения на более тихий голос
      // калибровка доезжает за ~2–3 tau речи; паузы между ходами пик обнуляют до
      // пола — первый слог нового хода вновь взводит его мгновенной атакой.
      decayTau: 4,
      // Относительный гейт: доля бегущего пика, ниже которой рот закрыт
      // (разделение слов; аналог noiseGate в нормированной шкале).
      gateRatio: 0.2,
      // Усиление нормированного уровня (0..1) → раскрытие рта; кап — jawMax.
      levelScale: 1.15,
    },

    // В режиме system1 и при отсутствии весов формант смешиваем выражения
    // рта по частоте пересечения нуля в том же буфере, что и RMS. У ярких
    // звуков сильнее ih/ee, у округлых — ou/oh, в середине — aa.
    // Если нужных форм нет или vowels.enabled выключен, остаются aa и oh.
    vowels: {
      enabled: true,
      zcrDark: 0.03, // нормализация ZCR: ниже — максимально «тёмный» звук (о/у)
      zcrBright: 0.18, // выше — максимально «яркий» (и/е, шипящие)
      smoothing: 0.35, // сглаживание яркости (lerp/кадр) — гасит мерцание форм
      brightShapes: ['ih', 'ee'], // формы «яркого» рта (берётся первая существующая)
      darkShapes: ['ou', 'oh'], // формы «тёмного»/округлого рта
      // Веса боковых форм > 1 намеренно: их морфы двигают рот слабее 'aa', а
      // финальный вес выражения всё равно клампится в 0..1 — форма просто
      // прожимается сильнее и читается без вглядывания.
      brightAmount: 1.4, // вес яркой формы относительно 'aa'
      darkAmount: 1.25, // вес тёмной формы
      // Вес самой 'aa' (вертикальное раскрытие; применяется и в фолбэке без форм).
      // Нормированный уровень часто достигает максимума. Ограничиваем
      // вклад aa, чтобы рот не раскрывался слишком широко.
      aaAmount: 0.8,
      // Подмес 'aa' к боковым полосам: формы ih/ou раскрывают рот заметно слабее
      // 'aa', и без подмеса артикуляция мельчает (плохо видна издалека). Доля
      // веса боковых полос, добавляемая обратно в 'aa'; 0 = чистые формы.
      baseAaShare: 0.3,
    },
  },

  idle: {
    poseLerpSpeed: 0.06,
    // Фиксация ног: idle-покачивание пишет таз (hips) — поворот + сдвиг, а ноги
    // как его дети наследуют это движение и «скользят маятником» (заметно в полный
    // рост в режиме редактирования). При lockLegs=true: (1) бёдра контр-вращаются на
    // величину поворота таза, оставаясь вертикальными в мире (см. stabilizeLegs());
    // (2) гасится горизонтальный сдвиг таза (idle + речевой перенос веса), иначе вся
    // модель едет вбок. Покачивание верха сохраняется через поворот таза/позвоночника
    // (корпус качается вокруг неподвижного таза), вертикальный микро-бобинг остаётся.
    lockLegs: true,
    swayFrequency: 0.28,
    swayFrequencySecondary: 0.43,
    hipsSwayAmplitude: 0.012,
    hipsBobAmplitude: 0.003,
    spineYawAmplitude: 0.035,
    spineRollAmplitude: 0.02,
    armSwingAmplitude: 0.035,

    // Базовая A-поза подходит разным скелетам. При изменении углов рук проверьте
    // несколько моделей. Сильный поворот предплечья заметно зависит от рига.
    arms: {
      dropGap: 0.27, // отступ руки от вертикали, рад: отводит кисти от бёдер при нейтральных плечах
      forwardTilt: 0.1, // лёгкий вынос рук вперёд, рад
      upperTwist: 0.05, // доворот плеча вокруг вертикали, рад
      elbowBend: 0.05, // сгиб локтя, рад
      forearmTwist: -0.25, // твист предплечья (пронация), рад — крутит ладонь
    },

    // В покое сгиб усиливается от указательного пальца к мизинцу. Большой палец
    // приведён к указательному и чуть согнут к ладони. Углы указаны в радианах.
    // buildHandPoseTargets вычисляет оси и цели при загрузке, updateHandPose
    // подводит к ним кисть каждый кадр. При enabled: false остаётся исходная
    // поза, что также учитывает collectClipTargets при воспроизведении VRMA.
    hands: {
      enabled: true,
      // Доворот кисти в запястье вокруг оси предплечья, «+» = пронация (тыл кисти к
      // камере), 0 — выключено. Геометрия: с idle-позой рук (ладонь к бедру,
      // forearmTwist −0.25) кисть висит почти ребром к камере — тыл повёрнут к ней лишь
      // на ~16°, большой палец смотрит в объектив, четыре пальца стоят друг за другом в
      // глубину, и веер spread (он в плоскости ладони) проецируется на экран лишь на ~⅓.
      // При довороте на 0.2–0.4 рад кисть выглядит вывернутой. Для исходного
      // ракурса оставляем её ребром к камере. Видимый веер даёт curlByFinger.
      // Доворот позволяет подстроить запястье под другие риги и ракурсы.
      wristPronation: 0,
      // Углы сгиба трёх суставов в радианах. С множителями curlByFinger
      // суммарный сгиб от указательного пальца до мизинца составляет
      // примерно 12°, 37°, 56° и 70° соответственно.
      curl: { proximal: 0.24, intermediate: 0.38, distal: 0.19 },
      // В ракурсе ребром разный сгиб пальцев разводит их кончики в плоскости
      // кадра, тогда как spread в основном меняет расстояние до камеры.
      curlByFinger: { index: 0.25, middle: 0.8, ring: 1.2, little: 1.5 },
      // Веер у основания в плоскости ладони, «+» = к большому пальцу.
      // Между указательным и мизинцем ~25°, самый большой зазор у указательного.
      spread: { index: 0.25, middle: 0.065, ring: -0.045, little: -0.185 },
      // На проверенных ригах VRoid подушечка большого пальца уже направлена
      // к центру ладони. Приведение и сгиб выполняем вокруг нормали к ладони.
      // Поворот вокруг оси в плоскости ладони визуально выгибал сустав назад.
      thumb: {
        adduct: 0.25, // приведение пясти к указательному
        curl: { proximal: 0.15, distal: 0.15 }, // сгиб фаланг, туда же
      },
    },

    // Дрейф головы в тишине (тихий профиль,
    // малый диапазон, редкая смена цели, ленивая пружина). Голова слегка живёт и
    // когда агент молчит. Вклад гаснет: в речи — по speechEnv (там работает свой
    // дрейф speech.head.jitter), при слушании — по listen.stillness (внимание =
    // замирание, как у idle-покачивания корпуса). Механика та же: случайная цель
    // → демпфированная пружина (updateHeadIdleDrift).
    headDrift: {
      enabled: true,
      pitchRange: 0.02, // ±рад (~1.1°) — цель наклона вперёд/назад
      yawRange: 0.045, // ±рад (~2.6°) — цель поворота
      tiltRange: 0.04, // ±рад (~2.3°) — цель наклона к плечу
      retargetMinSec: 6, // мин. пауза до смены цели, с (ленивее речевого дрейфа)
      retargetMaxSec: 15, // макс. пауза, с
      stiffness: 6, // мягкая пружина — ленивый доезд до цели (~1.6 с)
      dampingRatio: 1.0, // 1 = критическое демпфирование
    },

    // В кадре по умолчанию камера примерно на 3° ниже глаз. Поверх постоянного
    // наклона к камере добавляем движения речи, слушания и покоя. Знак leanSign
    // учитывает VRM0 и VRM1. При нулевых значениях наклон отключён.
    // Если направление взгляда уже задано рисунком глаз, дополнительная поправка
    // может дать взгляд исподлобья. Проверяйте на нескольких аватарах.
    headBase: {
      pitch: 0.04, // голова, рад (~2.3°)
      neckPitch: 0.015, // шея, рад (~0.9°); итоговый наклон лица = шея + голова
    },
  },

  // Речевой слой «оживления» (System 1) — ДОПОЛНЯЕТ анимацию рта во время TTS,
  // не меняя спокойный режим. Активен только пока идёт речь (audio.isSpeaking()):
  // плавная огибающая speechEnv нарастает/затухает, и при затухании слой полностью
  // перестаёт трогать позу — idle работает как раньше. Всё тюнится здесь.
  speech: {
    enabled: true,
    attack: 0.08, // скорость нарастания «оживления» при начале речи (lerp/кадр)
    release: 0.05, // скорость затухания после окончания речи (lerp/кадр)

    // МЕДЛЕННАЯ огибающая энергии речи (state.speechEnergy) — для масштабирования
    // движений головы (head.energyGain) и мимики (face.levelBoost). Отдельная от
    // липсинкового state.audioLevel НАМЕРЕННО: тот сглажен быстро (чтобы попадать
    // в слоги), и амплитуда движений от него дрожала послогово — голова дёргалась.
    // Эта огибающая надувается/сдувается за секунды: энергичная фраза плавно
    // «расшевеливает», пауза плавно успокаивает.
    energyAttack: 0.06, // нарастание энергии (lerp/кадр, ~1 с до максимума)
    energyRelease: 0.025, // спад (lerp/кадр, ~2 с до покоя)

    // Голова/шея: кивки + лёгкий поворот/наклон во время речи. Кости head/neck
    // больше никто не пишет, поэтому задаются ОТНОСИТЕЛЬНО rest-позы (точно, без
    // конфликтов, при затухании возвращаются к rest).
    head: {
      enabled: true,
      neckFactor: 0.45, // доля движения, передаваемая на шею (цепочка)

      // Связь движений с энергией речи: диапазон целей дрейфа
      // масштабируется МЕДЛЕННОЙ огибающей энергии (speech.energyAttack/Release,
      // НЕ послоговой громкостью — та дёргала голову) — на энергичной фразе
      // голова расходится шире, в тихой успокаивается. 0 = постоянный диапазон.
      energyGain: 0.7,

      // Джиттер-дрейф (по образцу VMagicMirror NonImageBasedMotion/
      // Jitter): случайная цель (pitch/yaw/tilt равномерно из диапазонов ниже)
      // раз в retargetMin..MaxSec, к цели голова едет демпфированной пружиной —
      // паттерн «повернулся-замер», как у живого собеседника. Синусоиды убраны
      // ОСОЗНАННО (не возвращать): симметричные реверсы yaw читались жестом
      // «нет» (поймано на живой проверке). В дрейфе без реверсов безопасен даже
      // лёгкий pitch — кивком он не читается.
      jitter: {
        pitchRange: 0.034, // ±рад (~1.9°) — цель наклона вперёд/назад
        yawRange: 0.077, // ±рад (~4.4°) — цель поворота
        tiltRange: 0.068, // ±рад (~3.9°) — цель наклона к плечу
        retargetMinSec: 0.9, // мин. пауза до смены цели, с
        retargetMaxSec: 2.5, // макс. пауза, с
        stiffness: 15, // жёсткость пружины (выше = бодрее доезжает до цели)
        dampingRatio: 1.0, // 1 = критическое демпфирование; <1 — лёгкий перелёт цели
      },

      // Акцентный кивок на громком слоге выключен. Даже сглаженный кивок
      // может появляться не к месту. При enabled: true движение устроено так.
      // НЕ мгновенный импульс, а гладкий бамп sin²(π·t) длиной durationSec —
      // нулевая скорость на входе и выходе, «тика» нет. Триггер: сглаженная
      // громкость (state.audioLevel) пересекла threshold вверх; гистерезис
      // (rearmBelow) и пауза minIntervalSec + случайные 0..intervalJitterSec
      // (фиксированная пауза читалась метрономом). Направление «вниз» — leanSign.
      accent: {
        enabled: false,
        amp: 0.04, // глубина кивка, рад
        durationSec: 0.7, // длительность бампа, с (короче = резче)
        threshold: 0.5, // порог сглаженной громкости для триггера
        rearmBelow: 0.25, // «перезарядка»: уровень должен упасть ниже между кивками
        minIntervalSec: 4.0, // минимальная пауза между кивками, с
        intervalJitterSec: 2.5, // случайная добавка к паузе (0..N с) — снимает периодичность
      },
    },

    // Корпус: добавки к slerp-целям spine/chest (state.speechSpine*/ChestPitch) +
    // вертикальный «бобинг» hips. Кости пишут штатные писатели (idle/breathing),
    // речевой слой только модулирует их цель → без накопления, возврат к idle.
    body: {
      enabled: true,
      swayFreq: 0.32, // базовая частота покачивания корпуса, Гц
      pitchAmp: 0.01, // spine наклон вперёд/назад, рад
      yawAmp: 0.012, // spine поворот, рад
      rollAmp: 0.008, // spine крен, рад
      chestPitch: 0.02, // доп. подача груди на громких слогах (по audioLevel), рад

      // Боковое покачивание корпуса (hips влево/вправо) — еле заметный перенос
      // веса с ноги на ногу, как idle витуберов. Низкая частота + малая амплитуда.
      shiftFreq: 0.11, // частота бокового переноса, Гц (период ~9с — редко)
      shiftAmp: 0.006, // амплитуда по X, ед. модели — держать маленькой (еле видно)
    },

    // Мимика: мягкий пульс дружелюбного выражения во время речи. Берётся первое
    // существующее у модели имя из списка; комбинируется с микровыражениями через
    // max, чтобы их не стирать. Если ни одного выражения нет — слой пропускается.
    face: {
      enabled: true,
      expressions: ['happy', 'relaxed'],
      amount: 0.28, // максимальный вес выражения
      freq: 0.7, // базовая частота пульса, Гц (в коде — два несоизмеримых синуса,
      // чтобы ритм не читался как метроном)
      levelBoost: 0.3, // вклад МЕДЛЕННОЙ энергии речи в пульс: на энергичной фразе улыбка ярче

      // Бровь/удивление на акцентах (громких слогах) — выразительность лица.
      brow: {
        enabled: true,
        expression: 'surprised', // имя выражения брови/удивления у модели
        threshold: 0.35, // порог громкости, с которого поднимается бровь
        gain: 0.6, // усиление
        max: 0.35, // максимальный вес
        smooth: 0.2, // сглаживание (lerp/кадр)
      },
    },

    // Разовый кивок-«акцент» на границах фраз. Детектируется ПО ОГИБАЮЩЕЙ звука
    // (подъём громкости после короткой паузы) — без связи с когнитивным слоем,
    // рендер остаётся развязан. Импульс затухает → голова коротко кивает и
    // возвращается.
    sentenceNod: {
      enabled: false, // отключён: резкий кивок-импульс читался как нервный тик
      amp: 0.06, // глубина кивка, рад
      gapSec: 0.18, // мин. длительность «паузы» перед фразой, с
      onsetLevel: 0.12, // порог громкости, считающийся началом фразы
      decay: 0.4, // затухание импульса (lerp к 0 за кадр)
    },
  },

  // Саккады глаз — редкие мелкие подёргивания взгляда (как у живых/витуберов).
  // Работают ВСЕГДА (и в простое, и в речи). Кости leftEye/rightEye больше никто
  // не пишет → ставятся от rest; если у модели нет глазных костей — просто no-op.
  eyes: {
    enabled: true,
    minInterval: 900, // мин. пауза между саккадами, мс
    maxInterval: 3200, // макс. пауза, мс
    rangeX: 0.05, // амплитуда вверх/вниз (pitch), рад
    rangeY: 0.08, // амплитуда влево/вправо (yaw), рад
    centerBias: 0.4, // доля саккад «обратно в центр» (взгляд не уплывает)
    snap: 0.35, // скорость скачка к новой цели (lerp/кадр) — быстрый саккад
    // При holdCenterWhileSpeaking во время речи уменьшаем амплитуду саккад
    // и чаще возвращаем взгляд в центр. Нулевая амплитуда фиксирует взгляд.
    // Во время клипа и при listen.lockGaze случайные саккады приостанавливаем.
    holdCenterWhileSpeaking: true,
    speakingSaccadeScale: 0.35, // масштаб амплитуды саккад во время речи (0..1)
    speakingCenterBias: 0.65, // мин. доля возвратов в центр во время речи
  },

  // Микрореакция «слушаю»: когда говорит ПОЛЬЗОВАТЕЛЬ (голос — VAD/PTT, или фокус
  // в чате), модель «навостряет уши» — лёгкий наклон корпуса вперёд + наклон/доворот
  // головы, фиксация взгляда, бровь и моргание на старте, лёгкое замирание тела.
  // Сигнал приходит через AvatarAudioProvider.getUserAttention(). Пока говорит
  // САМА модель (TTS) — реакция подавляется (приоритет у речи). Всё за флагами.
  listen: {
    enabled: true,
    attack: 0.06, // скорость нарастания реакции (lerp/кадр)
    release: 0.05, // скорость затухания
    chatLevel: 0.5, // интенсивность реакции при фокусе в чате (легче, чем голос=1)

    leanAmp: 0.05, // наклон корпуса ВПЕРЁД (spine pitch, рад) — знак авто-калибруется

    headPitch: 0, // наклон головы вперёд/вниз (0 — выкл; знак pitch у моделей разный)
    headYaw: 0.05, // едва заметный доворот головы
    headTilt: 0.08, // наклон головы вбок («прислушивается», cock) — знак не критичен

    lockGaze: true, // фиксировать взгляд по центру, пока слушает (саккады выкл)
    stillness: 0.5, // насколько гасить idle-покачивание во время слушания (0..1)

    // Бровь/удивление коротким импульсом В МОМЕНТ начала речи (только голос).
    brow: { enabled: true, expression: 'surprised', amp: 0.25 },
    browDecay: 0.06, // затухание импульса брови (lerp к 0 за кадр)

    blinkOnStart: true, // одиночное моргание в момент начала речи юзера (только голос)
  },

  // Слой VRMA-клипов (playAnimation/stopAnimation): готовые keyframe-анимации
  // (@pixiv/three-vrm-animation) ПОВЕРХ процедурных рефлексов. Процедурный слой
  // не отключается: каждый кадр клип блендится per-bone с «живой» процедурной
  // позой по огибающей clipWeight (см. updateClipLayer). Здесь только фейды.
  clip: {
    fadeInSec: 0.45, // кроссфейд входа: процедурная поза → клип, с
    // Фейд-аут адаптивный: длительность растёт с «дальностью» конечной позы клипа
    // от позы покоя (computeFadeOutSec) — большое перемещение за короткий фейд
    // читается как «переключение». Близкая поза → fadeOutSec, далёкая → farFadeOutSec.
    fadeOutSec: 0.7, // мин. затухание: конечная поза близка к покою, с
    farFadeOutSec: 1.8, // макс. затухание: конечная поза далека от покоя, с
    farPoseAngle: 1.0, // рад; угловое расстояние кости от rest, считающееся «далёким»
    farPoseOffset: 0.3, // ед. мира; смещение таза от rest, считающееся «далёким»
    retriggerFadeOutSec: 0.22, // ускоренный фейд-аут при вытеснении клипа новым
  },

  camera: { fov: 25, near: 0.01, far: 100 },

  // Режим редактирования положения модели (setEditMode): drag — вращение
  // (yaw/pitch вокруг центра модели), правая кнопка или Shift+drag — перемещение
  // по вертикали, колесо — масштаб. Обработчики событийные, вешаются только на
  // время режима — вне его нагрузки нет вообще.
  edit: {
    rotateSpeed: 0.005, // рад на пиксель перемещения мыши
    zoomSpeed: 0.0015, // чувствительность колеса (экспоненциальный шаг масштаба)
    moveSpeed: 1.0, // множитель вертикального перемещения (1 = модель следует за курсором)
    minScale: 0.4, // нижний предел масштаба
    maxScale: 2.5, // верхний предел масштаба
    maxPitch: 1.1, // кламп наклона вперёд/назад, рад (~63°) — не даёт перевернуть модель
    maxOffsetY: 1.5, // кламп вертикального смещения, ед. мира (± от дефолта)
  },

  // Ручки производительности рендера (настроены под интегрированные GPU /
  // слабое железо). Всё тюнится: выше значения = качество, ниже = дешевле.
  render: {
    // При ограничении 1.5 основной кадр на Retina был заметно менее чётким,
    // чем превью. Переход с 1.5 на 2 увеличивает число фрагментов примерно в 1.8 раза.
    maxPixelRatio: 2,
    // На экранах 1x рисуем с двойной плотностью, а уменьшает кадр композитор.
    // Одного MSAA мало: внутри волос и вырезанной ткани остаются ступеньки.
    minPixelRatio: 2,
    // Сглаживания зависят от времени кадра (perFrame), поэтому кап не меняет темп.
    maxFPS: 60, // кап кадров; null/0 = без капа (частота дисплея)

    // Главный выключатель теней. shadows: false → shadow map не создаётся вовсе
    // (самый дешёвый вариант): свет не кастует, меши не кастуют/не принимают,
    // тротлинг и адаптивное отключение теней становятся no-op.
    shadows: false,
    shadowMapSize: 512, // разрешение shadow map на кастующий источник

    // Тротлинг теней — shadow map обновляется реже, чем кадры рендера.
    // Аватар почти неподвижен, визуально это практически незаметно.
    // shadowThrottle: false → тени обновляются каждый кадр (исходное поведение).
    shadowThrottle: true,
    shadowUpdateFPS: 10,

    // Замедление, когда окно НЕ в фокусе.
    // idleWhenUnfocused: false → полный FPS в фоне (например, для стриминга).
    // По умолчанию выключено: на рабочем столе окно обычно видно и без фокуса, и 8 FPS
    // там заметны. Скрытое окно останавливается само (requestAnimationFrame).
    idleWhenUnfocused: false,
    unfocusedFPS: 30,

    // При устойчиво низком FPS сначала ограничиваем pixelRatio значением 1,
    // затем отключаем тени. Качество восстанавливается при пересоздании движка.
    // По умолчанию адаптация выключена, поскольку прогрев модели и выход
    // из паузы могли надолго снизить чёткость. На этих переходах вызываем
    // resetFpsMeasurement, чтобы начать замер заново.
    adaptiveQuality: false,
    adaptiveTargetFPS: 24,
    // Столько секунд после onLoaded исключаем из замера FPS. Загрузка текстур
    // и компиляция шейдеров могут временно замедлить первые кадры.
    adaptiveGraceSec: 10,
    // Сколько FPS должен продержаться ниже цели (непрерывно, вне грейса), прежде
    // чем качество шагнёт вниз. Длинное нарочно: короткие дипы (GC, чужое
    // приложение заняло GPU, термоскачок) не должны давать вечный даунгрейд.
    adaptiveSustainSec: 8,
  },

  // Свет и экспозицию сверяем с превью каталога в avatar-thumbnail.ts.
  // Сильные источники с низкой экспозицией и PBR Neutral обесцвечивали
  // светлые участки, холодная палитра давала синеву на коже. Расположение
  // источников задаёт setupLighting().
  lighting: {
    // Кривая тонмаппинга — как линейный свет отображается на экран.
    //   'none': как у генератора превью — цвета проходят без изменений
    //     (albedo × свет), в точности совпадает с превью каталога.
    //   'neutral' (Khronos PBR Neutral): не даёт ярким материалам клипаться,
    //     но сплющивает/обесцвечивает света (прежний «молочный» вид).
    //   'aces': кинематографично, но обесцвечивает и выбивает света в белый.
    //   'agx': филмик, очень сильный завал светов (может выглядеть площе).
    //   'cineon' / 'reinhard' / 'linear': остальные варианты.
    // Смена кривой меняет смысл `exposure` — после переключения перепроверить.
    toneMapping: 'none',

    exposure: 1.0, // renderer.toneMappingExposure — общая яркость. ВАЖНО: при
    //   toneMapping 'none' three.js её игнорирует (no-op); работает только с
    //   включённой кривой. Держим 1.0, чтобы смена кривой читалась предсказуемо.
    ambient: 0, // плоская заливка со всех сторон — НЕ имеет направления, высокие
    //   значения убивают градиенты формы (контуры/складки). В превью-риге нет.
    hemi: 1.6, // заливка небо/пол — основной мягкий базовый свет превью-рига

    // ВСЕ источники ниже — DIRECTIONAL (key/fill/rim конвертированы из спотов,
    // bottom — из point): ни конуса, ни затухания по дистанции → модель освещена
    // равномерно с головы до ног, и пользовательское перемещение (offsetY /
    // докатка камеры) не может затемнить её часть. Позиции + targetHeight задают
    // только НАПРАВЛЕНИЕ луча. Интенсивности повторяют превью-риг: hemi 1.6 /
    // ключ 1.4 / fill 0.6, остальные по умолчанию выключены (поднимать по вкусу).
    dir: 1.4, // ГЛАВНЫЙ ключевой свет — спереди-сверху-справа, даёт объём/контур
    keySpot: 0, // доп. верхний ключ (экс-спот) — в превью-риге выключен
    fillSpot: 0.6, // мягкий заполняющий слева
    rimSpot: 0, // зелёный контровой акцент сзади — 0 для нейтрального вида
    bottomFill: 0, // тусклый отскок снизу-спереди (экс-point) — выключен

    // Мировой Y, куда целятся лучи keySpot/fill/rim/bottom — только направление
    // (конуса больше нет). Выше = свет круче вниз, ниже = более плоский угол.
    targetHeight: 1.1,

    // Палитра совпадает с превью. Холодные источники дают синеву на коже.
    // Для более тёплого оттенка можно сдвинуть dir и keySpot к 0xffe8cc.
    colors: {
      ambient: 0xffffff, // плоская заливка (по умолчанию выключена)
      hemiSky: 0xffffff, // заливка «небо» сверху
      hemiGround: 0x444444, // отскок «от пола» снизу (тусклый серый, без оттенка)
      dir: 0xffffff, // КЛЮЧЕВОЙ свет
      keySpot: 0xffffff, // доп. верхний ключ (по умолчанию выключен)
      fill: 0xffffff, // мягкий заполняющий слева
      rim: 0x00ff44, // зелёный контровой акцент (интенсивность = rimSpot, сейчас 0)
      bottom: 0xffffff, // нижний отскок (по умолчанию выключен)
    },
  },
};

// ============================================
// ВНУТРЕННИЕ ТИПЫ / ХЕЛПЕРЫ
// ============================================

type BlinkPhase = 'idle' | 'closing' | 'opening';

interface RestPoseEntry {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
}

// Изменяемое покадровое состояние движка (см. структуру в исходном main.js демо).
interface EngineState {
  audioLevel: number;
  smoothAudioLevel: number;
  agcPeak: number; // бегущий пик RMS для авто-гейна липсинка (audio.agc)
  blinkWeight: number;
  nextBlink: number;
  blinkPhase: BlinkPhase;
  blinkStart: number;
  isDoubleBlink: boolean;
  doubleBlinkDone: boolean;
  breathTime: number;
  breathCycle: number;
  loaded: boolean;
  microExpressionTime: number;
  idleTime: number;
  speechEnv: number; // огибающая «оживления» речи (0..1), сглаженная
  speechTime: number; // фаза речевых синусоид (накапливается покадрово)
  // Речевые добавки к КОРПУСУ. updateSpeechMotion только пишет их сюда, а
  // применяют их ШТАТНЫЕ писатели костей (updateIdlePose для spine,
  // updateBreathing для chest), добавляя к своей slerp-цели. Так на spine/chest
  // остаётся ровно один писатель → нет накопления, при затухании речи → 0.
  speechSpinePitch: number;
  speechSpineYaw: number;
  speechSpineRoll: number;
  speechChestPitch: number;
  speechHipsX: number; // боковой перенос корпуса (добавка к hips X в updateIdlePose)
  // Доп. речевая мимика/жесты
  wasSpeaking: boolean; // для детекта старта реплики (моргание/кивок)
  nodImpulse: number; // затухающий импульс кивка-акцента на границах фраз
  speechQuietTime: number; // накопленная «тишина» для детекта начала фразы, с
  browWeight: number; // сглаженный вес брови/удивления на акцентах
  mouthBrightness: number; // сглаженная «яркость» звука (0..1) для форм рта
  accentStartSec: number; // старт активного акцент-кивка (по speechTime), с
  accentArmed: boolean; // гистерезис акцент-кивка: готов ли новый триггер
  accentNextAllowedSec: number; // время (по speechTime), раньше которого кивка не будет
  speechEnergy: number; // МЕДЛЕННАЯ огибающая энергии речи (0..1) — голова/мимика
  // Джиттер-дрейф головы (VMagicMirror-паттерн): цель, текущая поза и скорость
  // пружины по трём осям (X=pitch, Y=yaw, Z=roll) + таймер смены цели.
  headJitterTargetX: number;
  headJitterTargetY: number;
  headJitterTargetZ: number;
  headJitterX: number;
  headJitterY: number;
  headJitterZ: number;
  headJitterVelX: number;
  headJitterVelY: number;
  headJitterVelZ: number;
  headJitterNextSec: number; // время следующей смены цели (по speechTime), с
  // Джиттер-дрейф головы в тишине (idle.headDrift) — та же механика на своих
  // часах (idleDriftTime); weight — вес вклада (гаснет в речи/при слушании).
  idleDriftTime: number;
  idleDriftTargetX: number;
  idleDriftTargetY: number;
  idleDriftTargetZ: number;
  idleDriftX: number;
  idleDriftY: number;
  idleDriftZ: number;
  idleDriftVelX: number;
  idleDriftVelY: number;
  idleDriftVelZ: number;
  idleDriftNextSec: number;
  idleDriftWeight: number;
  // Саккады глаз
  eyeCurX: number;
  eyeCurY: number; // текущее смещение взгляда (рад)
  eyeTargetX: number;
  eyeTargetY: number; // цель саккады
  nextSaccade: number; // время следующей саккады (performance.now)
  // Микрореакция «слушаю» (на речь пользователя)
  listenEnv: number; // огибающая реакции (0..1)
  listenSpinePitch: number; // наклон корпуса вперёд (добавка к spine slerp в idle)
  listenHeadX: number;
  listenHeadY: number;
  listenHeadZ: number; // дельты головы (суммирует updateHead)
  listenBrowImpulse: number; // затухающий импульс брови на старте
  wasListening: boolean; // фронт голосового «слушания» (для брови/моргания)
  listenBlinkPending: boolean; // флаг «моргнуть на старте» (читает updateBlink)
  // Дельты головы от речевого слоя (суммирует updateHead вместе с listenHead*)
  speechHeadX: number;
  speechHeadY: number;
  speechHeadZ: number;
}

// Шаг демпфированной пружины (полуявный Эйлер) — общий для джиттер-дрейфов
// головы (речевого и «тихого»). При dampingRatio 1 — критическое демпфирование
// (без перелёта цели), <1 — лёгкий перелёт. dt ОБЯЗАН быть клампнут вызывающим
// (большой шаг после паузы rAF разносит явный интегратор).
function springStep(
  pos: number,
  vel: number,
  target: number,
  stiffness: number,
  dampingRatio: number,
  dt: number,
): [number, number] {
  const damping = 2 * Math.sqrt(stiffness) * dampingRatio;
  const newVel = vel + (stiffness * (target - pos) - damping * vel) * dt;
  return [pos + newVel * dt, newVel];
}

function createInitialState(): EngineState {
  return {
    audioLevel: 0,
    smoothAudioLevel: 0,
    agcPeak: 0,
    blinkWeight: 0,
    nextBlink: 0,
    blinkPhase: 'idle',
    blinkStart: 0,
    isDoubleBlink: false,
    doubleBlinkDone: false,
    breathTime: 0,
    breathCycle: 0,
    loaded: false,
    microExpressionTime: 0,
    idleTime: 0,
    speechEnv: 0,
    speechTime: 0,
    speechSpinePitch: 0,
    speechSpineYaw: 0,
    speechSpineRoll: 0,
    speechChestPitch: 0,
    speechHipsX: 0,
    wasSpeaking: false,
    nodImpulse: 0,
    speechQuietTime: 0,
    browWeight: 0,
    mouthBrightness: 0.5,
    accentStartSec: -999,
    accentArmed: true,
    accentNextAllowedSec: 0,
    speechEnergy: 0,
    headJitterTargetX: 0,
    headJitterTargetY: 0,
    headJitterTargetZ: 0,
    headJitterX: 0,
    headJitterY: 0,
    headJitterZ: 0,
    headJitterVelX: 0,
    headJitterVelY: 0,
    headJitterVelZ: 0,
    headJitterNextSec: 0,
    idleDriftTime: 0,
    idleDriftTargetX: 0,
    idleDriftTargetY: 0,
    idleDriftTargetZ: 0,
    idleDriftX: 0,
    idleDriftY: 0,
    idleDriftZ: 0,
    idleDriftVelX: 0,
    idleDriftVelY: 0,
    idleDriftVelZ: 0,
    idleDriftNextSec: 0,
    idleDriftWeight: 0,
    eyeCurX: 0,
    eyeCurY: 0,
    eyeTargetX: 0,
    eyeTargetY: 0,
    nextSaccade: 0,
    listenEnv: 0,
    listenSpinePitch: 0,
    listenHeadX: 0,
    listenHeadY: 0,
    listenHeadZ: 0,
    listenBrowImpulse: 0,
    wasListening: false,
    listenBlinkPending: false,
    speechHeadX: 0,
    speechHeadY: 0,
    speechHeadZ: 0,
  };
}

// «Тихий» провайдер по умолчанию: липсинк/речевые слои не активируются,
// аватар живёт в спокойном idle. Реальный провайдер подключит когнитивный слой.
const SILENT_AUDIO_PROVIDER: AvatarAudioProvider = {
  isSpeaking: () => false,
  isRealAudio: () => false,
  getTimeDomainData: () => null,
  getUserAttention: () => 'none',
};

// Глубокий merge переопределений конфига поверх дефолтов (массивы и примитивы
// заменяются целиком).
function deepMerge<T extends object>(base: T, override: DeepPartial<T> | undefined): T {
  if (!override) return base;
  const out = { ...base } as Record<string, unknown>;
  for (const [key, value] of Object.entries(override)) {
    const baseValue = (base as Record<string, unknown>)[key];
    if (
      value !== null &&
      typeof value === 'object' &&
      !Array.isArray(value) &&
      baseValue !== null &&
      typeof baseValue === 'object' &&
      !Array.isArray(baseValue)
    ) {
      out[key] = deepMerge(baseValue as object, value as DeepPartial<object>);
    } else if (value !== undefined) {
      out[key] = value;
    }
  }
  return out as T;
}

// Тонмаппинг настраивается через config.lighting.toneMapping (заметки — там же).
const TONE_MAPPING: Record<string, THREE.ToneMapping> = {
  none: THREE.NoToneMapping,
  linear: THREE.LinearToneMapping,
  reinhard: THREE.ReinhardToneMapping,
  cineon: THREE.CineonToneMapping,
  aces: THREE.ACESFilmicToneMapping,
  agx: THREE.AgXToneMapping,
  neutral: THREE.NeutralToneMapping,
};

const HUMANOID_REST_BONES = [
  'head',
  'neck',
  'leftEye',
  'rightEye',
  'hips',
  'spine',
  'chest',
  'upperChest',
  'leftShoulder',
  'rightShoulder',
  'leftUpperArm',
  'rightUpperArm',
  'leftLowerArm',
  'rightLowerArm',
  'leftUpperLeg',
  'rightUpperLeg',
] as const;

// Кости, которые «фиксируем» при lockLegs: контр-вращаем бёдра на поворот таза,
// чтобы ноги не качались маятником (см. AvatarEngine.stabilizeLegs). Голени и
// стопы — их дети, поэтому при зафиксированных бёдрах сами остаются вертикальными.
const LEG_LOCK_BONES = ['leftUpperLeg', 'rightUpperLeg'] as const;

// Временные объекты переиспользуются каждый кадр, чтобы не плодить мусор для GC —
// не создавать новые внутри главного цикла. Модульный уровень безопасен: JS
// однопоточный, значения не живут дольше одного вызова.
const tempVecA = new THREE.Vector3();
const tempVecB = new THREE.Vector3();
const tempVecC = new THREE.Vector3();
const tempVecD = new THREE.Vector3();
const tempVecE = new THREE.Vector3();
const tempQuatA = new THREE.Quaternion();
const tempQuatB = new THREE.Quaternion();
const tempEuler = new THREE.Euler();
const WORLD_UP = new THREE.Vector3(0, 1, 0);

// Кисти: четыре пальца по три фаланги (Proximal/Intermediate/Distal) +
// большой (Metacarpal/Proximal/Distal) — имена VRM1; three-vrm приводит к ним и VRM0
// (thumbProximal/Intermediate → thumbMetacarpal/Proximal). Оси — локальные оси
// нормализованных костей (в rest единичный поворот): твист кисти — X (ось предплечья),
// веер/приведение — Y, сгиб — Z.
const FINGER_NAMES = ['index', 'middle', 'ring', 'little'] as const;
const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);

// Преаллоцированные кватернионы для целей рук (не создаём мусор для GC в кадре)
const _armTargetL = new THREE.Quaternion();
const _armTargetR = new THREE.Quaternion();
const _shoulderTargetL = new THREE.Quaternion();
const _shoulderTargetR = new THREE.Quaternion();
const _lowerArmTargetL = new THREE.Quaternion();
const _lowerArmTargetR = new THREE.Quaternion();
// Компенсация поворота таза для фиксации ног (stabilizeLegs).
const _hipsLegComp = new THREE.Quaternion();

const PI2 = Math.PI * 2;
const MAX_QUALITY_LEVEL = 2;

// Допуск капа кадров, мс: кадр рисуется, если до его срока осталось не
// больше допуска. Без него устойчивое состояние аккумулятора лежит ровно на пороге
// решения, и дрожание performance.now() в rAF (доли мс) переворачивает «рисовать /
// пропустить»: при капе 30 на 60 Гц интервалы шли 2-1-3-2 обновления экрана вместо
// ровных 2-2-2 (в записи OBS 60 FPS — рывки). Средний FPS допуск не поднимает:
// аккумулятор шагает ровно на minDelta, опережение срока ограничено допуском.
const FRAME_CAP_TOLERANCE_MS = 2;

// Кап кэша распарсенных VRMA-клипов: движок — синглтон,
// который не диспозится, и безлимитная Map росла бы всю жизнь приложения по
// мере роста числа имён клипов. Вытеснение — LRU (см. parseVrma).
const VRMA_CACHE_MAX = 32;

// ============================================
// ДВИЖОК
// ============================================

export class AvatarEngine {
  readonly config: AvatarEngineConfig;
  readonly getAnimationSettings: AvatarEngineOptions['getAnimationSettings'];

  private readonly callbacks: AvatarEngineOptions;
  private body?: AvatarBodyLayer;
  private interaction?: AvatarInteractionLayer;
  private mouth?: MouthRig;
  private usingFormants = false;
  private audio: AvatarAudioProvider;
  // Прозрачный инстанс (окно-компаньон): фон — alpha 0, setBackgroundColor — no-op.
  private readonly transparent: boolean;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly ktx2Loader: KTX2Loader;
  private readonly gltfLoader: GLTFLoader;
  private readonly clock = new THREE.Clock();
  private readonly viewport: AvatarViewport;
  private readonly resizeObserver: ResizeObserver;

  private state = createInitialState();

  // Хэндлы загруженной модели
  private refs = {
    vrm: null as VRM | null, // инстанс VRM (@pixiv/three-vrm)
    model: null as THREE.Group | null, // THREE.Group (корень сцены модели)
    // Обёртка над моделью для пользовательского transform (повороты/offsetY;
    // масштаб живёт на камере — см. applyCameraDolly). Пивот — центр модели,
    // поэтому вращение не уводит бюст из кадра. Scale обёртки всегда 1.
    modelRoot: null as THREE.Group | null,
    // Базовая позиция обёртки (= пивот при загрузке); offsetY добавляется к ней.
    basePivot: null as THREE.Vector3 | null,
    humanoidRestPose: {} as Partial<Record<string, RestPoseEntry>>,
    armDropSign: 1, // +1 или -1, автокалибруется под конкретную модель
    leanSign: 1, // +1 или -1, автокалибровка: какой знак pitch наклоняет корпус ВПЕРЁД
    // Цели расслабленной кисти: кость (запястье/палец) → целевой поворот,
    // считаются один раз при загрузке (buildHandPoseTargets), пишет updateHandPose.
    // Пусто — слой выключен или у модели нет костей кистей.
    handPoseTargets: [] as Array<{ node: THREE.Object3D; target: THREE.Quaternion }>,
  };

  // Пользовательский transform модели — источник истины (modelRoot — проекция).
  // Хранится отдельно от модели: setModelTransform можно звать до загрузки.
  private userTransform: AvatarTransform = { rotationX: 0, rotationY: 0, scale: 1, offsetY: 0 };

  // --- Слой VRMA-клипов (playAnimation/stopAnimation, см. updateClipLayer) ---
  // Один активный клип; новый вызов вытесняет текущий через ускоренный фейд-аут
  // (pendingClip стартует, когда вес дошёл до нуля). Кэш распарсенных VRMAnimation
  // переживает смену модели (клип пересоздаётся per-модель в startClip).
  private clipMixer: THREE.AnimationMixer | null = null;
  private clipAction: THREE.AnimationAction | null = null;
  private clipName: string | null = null;
  // Непустой токен принадлежит только автоматическому клипу. pendingClip
  // зарезервирован для явных команд, у них приоритет уже с начала разбора.
  private idleToken: string | null = null;
  private explicitLoads = 0;
  private idleAvailability?: (blocked: boolean, lookAt: boolean) => void;
  private idleBlocked?: boolean;
  private clipWeight = 0; // огибающая бленда 0..1 (валидна, пока есть clipAction)
  private clipPhase: 'in' | 'hold' | 'out' = 'in';
  // Кости из треков клипа. buf — для live-костей (есть процедурный писатель)
  // покадровый снапшот «живой» позы P; для остальных — пре-клип поза, снятая при
  // старте (к ней же кость возвращается фейд-аутом и финальным cleanup, иначе
  // кость без писателя навсегда осталась бы в позе клипа).
  private clipRotTargets: Array<{
    node: THREE.Object3D;
    buf: THREE.Quaternion;
    sample?: THREE.Quaternion;
    live: boolean;
  }> = [];
  private clipPosTargets: Array<{
    node: THREE.Object3D;
    buf: THREE.Vector3;
    sample?: THREE.Vector3;
    live: boolean;
  }> = [];
  // Expression-треки клипа (веса выражений): блендом не управляются (применяются
  // микшером как есть), но в cleanup обнуляются — иначе выражение, которое никто
  // из рефлексов не пишет, «залипло» бы после клипа.
  private clipWeightTargets: Array<{ weight: number }> = [];
  private pendingClip: {
    animation: VRMAnimation;
    name: string;
    repeat?: number | 'loop';
    onEnd?: () => void;
  } | null = null;
  // Колбэк конца жизни АКТИВНОГО клипа (штатное затухание, стоп, вытеснение, смена
  // модели/dispose — вызывается ровно один раз в любом исходе). Хост привязывает к
  // нему сопровождение клипа — например, остановку музыки (lib/animation-client.ts).
  private clipOnEnd: (() => void) | null = null;
  // Длительность текущего фейд-аута: считается лениво на первом кадре фазы 'out'
  // (computeFadeOutSec — адаптивно к «дальности» позы), null — ещё не считалась.
  private clipFadeOutSec: number | null = null;
  // Повтор клипа: кругов всего (Infinity — 'loop', без автозатухания) и общее
  // время клипа с учётом кругов. action.time на каждом круге LoopRepeat сбрасывается в 0,
  // поэтому ранний фейд-аут считается по этому счётчику.
  private clipLoops = 1;
  private clipElapsed = 0;
  private readonly vrmaCache = new Map<string, VRMAnimation>();
  private lookAtProxy: VRMLookAtQuaternionProxy | null = null;

  // --- Режим редактирования положения (drag-вращение/перемещение, колесо-масштаб) ---
  private editMode = false;
  private dragPointerId: number | null = null;
  private dragMode: 'rotate' | 'move' = 'rotate';
  private lastPointerX = 0;
  private lastPointerY = 0;

  // База для докатки камеры (масштаб = dolly): позиция/фокус, выставленные
  // авто-фреймингом до применения пользовательского масштаба.
  private readonly cameraBasePosition = new THREE.Vector3();
  private readonly cameraFocus = new THREE.Vector3();
  private cameraFramed = false;

  // Рендер-цикл на паузе (хост-страница скрыта) — см. setPaused().
  private paused = false;

  private disposed = false;
  private rafId = 0;
  // Токен поколения загрузки: superseded-загрузка (новая loadModel или dispose
  // во время await) не должна трогать сцену и колбэки.
  private loadToken = 0;

  // --- Служебное состояние главного цикла ---
  private lastFrameTime = performance.now();
  private lastShadowTime = 0;
  private fpsFrames = 0;
  private fpsLastTime = performance.now();
  private currentFps = 0;
  private frameStep = 1; // длительность кадра в кадрах 30 FPS, см. perFrame()

  // --- Слежение за фокусом окна (для замедления вне фокуса) ---
  private windowFocused = document.hasFocus();
  private readonly handleFocus = (): void => {
    this.windowFocused = true;
    // Шов фокуса: окно замера FPS содержит тротлённый до unfocusedFPS период —
    // судить по нему адаптивное качество нельзя (та же природа, что шов паузы).
    this.resetFpsMeasurement();
  };
  private readonly handleBlur = (): void => {
    this.windowFocused = false;
  };
  // Внешний держатель фокуса (см. setExternalFocusHold): «в фокусе другое окно
  // нашего приложения» — замедление вне фокуса не применяется.
  private externalFocusHold = false;

  // --- Адаптивное качество (только ВНИЗ, когда железо не держит целевой FPS) ---
  private qualityLevel = 0; // 0 = полное качество, растёт с каждым даунгрейдом
  private lowFpsSince = 0; // таймстамп, когда FPS впервые упал ниже цели
  private adaptiveGraceUntil = 0; // до этого времени просадки FPS не судим (прогрев после загрузки)

  // Перезапуск замера FPS на «швах» рендер-цикла (resume после паузы, возврат
  // фокуса, старт загрузки модели). Окно замера, охватившее паузу/тротлинг,
  // читается как FPS≈0, не являясь просадкой, а wall-clock lowFpsSince,
  // взведённый ДО шва, превращал такое окно в мгновенный даунгрейд (прецедент
  // переключение аватаров — пауза на странице Avatars сохраняла
  // взведённый lowFpsSince, sustain-таймер «тикал» сквозь паузу).
  private resetFpsMeasurement(): void {
    this.fpsFrames = 0;
    this.fpsLastTime = performance.now();
    this.lowFpsSince = 0;
  }

  constructor(container: HTMLElement, options: AvatarEngineOptions = {}) {
    this.callbacks = options;
    this.audio = options.audio ?? SILENT_AUDIO_PROVIDER;
    this.getAnimationSettings = options.getAnimationSettings;
    this.config = deepMerge(structuredClone(DEFAULT_CONFIG), options.config);

    const transparent = options.transparent ?? false;
    this.transparent = transparent;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: transparent,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    });
    this.viewport = new AvatarViewport(container, this.renderer);
    const aspect = this.viewport.apply(this.renderPixelRatio) ?? 1;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping =
      TONE_MAPPING[this.config.lighting.toneMapping] ?? THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = this.config.lighting.exposure;
    this.renderer.shadowMap.enabled = this.config.render.shadows;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    // При тротлинге теней обновление shadow map ведём вручную в цикле (см. animate()).
    this.renderer.shadowMap.autoUpdate =
      this.config.render.shadows && !this.config.render.shadowThrottle;
    // Прозрачный фон (компаньон) → clearColor с alpha 0; иначе тёмный непрозрачный.
    this.renderer.setClearColor(0x0a0a0a, transparent ? 0 : 1);
    // Пока ждём кадр, CSS растягивает последнее изображение на весь контейнер.
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(
      this.config.camera.fov,
      aspect,
      this.config.camera.near,
      this.config.camera.far,
    );

    this.setupLighting();

    // Loader: KTX2 (сжатые текстуры) + meshopt нужны VRM (это glTF).
    this.ktx2Loader = new KTX2Loader().setTranscoderPath(
      options.ktx2TranscoderPath ?? './libs/basis/',
    );
    this.ktx2Loader.detectSupport(this.renderer);

    this.gltfLoader = new GLTFLoader();
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);
    this.gltfLoader.setMeshoptDecoder(MeshoptDecoder);
    this.gltfLoader.register((parser) => new VRMLoaderPlugin(parser));
    // Парсер .vrma (расширение VRMC_vrm_animation) — на обычных .vrm он no-op.
    this.gltfLoader.register((parser) => new VRMAnimationLoaderPlugin(parser));

    // Сообщаем провайдеру желаемый fftSize анализатора (если он умеет).
    this.audio.configureAnalyser?.(this.config.audio.fftSize);

    // Размер берём от контейнера, не от window — движок может занимать часть
    // страницы (многостраничное приложение).
    this.resizeObserver = new ResizeObserver(() => this.viewport.invalidate());
    this.resizeObserver.observe(container);

    window.addEventListener('focus', this.handleFocus);
    window.addEventListener('blur', this.handleBlur);

    this.animate();
  }

  // Подключить/отключить источник звука (null → «тихая» заглушка).
  setAudioProvider(provider: AvatarAudioProvider | null): void {
    this.audio = provider ?? SILENT_AUDIO_PROVIDER;
    this.audio.configureAnalyser?.(this.config.audio.fftSize);
  }

  // ============================================
  // ПОЛЬЗОВАТЕЛЬСКИЙ TRANSFORM + РЕЖИМ РЕДАКТИРОВАНИЯ
  // ============================================

  /** Текущий пользовательский transform модели (копия — мутировать безопасно). */
  getModelTransform(): AvatarTransform {
    return { ...this.userTransform };
  }

  /**
   * Задать transform (частично или целиком) — например, восстановить сохранённый
   * при старте. Значения клампятся по config.edit; можно звать до загрузки модели
   * (применится, как только модель встанет в сцену).
   */
  setModelTransform(transform: Partial<AvatarTransform>): void {
    const cfg = this.config.edit;
    const t = this.userTransform;
    if (typeof transform.rotationX === 'number' && Number.isFinite(transform.rotationX)) {
      t.rotationX = THREE.MathUtils.clamp(transform.rotationX, -cfg.maxPitch, cfg.maxPitch);
    }
    if (typeof transform.rotationY === 'number' && Number.isFinite(transform.rotationY)) {
      t.rotationY = transform.rotationY;
    }
    if (typeof transform.scale === 'number' && Number.isFinite(transform.scale)) {
      t.scale = THREE.MathUtils.clamp(transform.scale, cfg.minScale, cfg.maxScale);
    }
    if (typeof transform.offsetY === 'number' && Number.isFinite(transform.offsetY)) {
      t.offsetY = THREE.MathUtils.clamp(transform.offsetY, -cfg.maxOffsetY, cfg.maxOffsetY);
    }
    this.applyUserTransform();
  }

  /** Сбросить положение/масштаб к дефолту (кадрирование бюста как при загрузке). */
  resetModelTransform(): void {
    this.setModelTransform({ rotationX: 0, rotationY: 0, scale: 1, offsetY: 0 });
  }

  /**
   * Цвет экранной подложки рендера (clearColor). Тема UI живёт в хосте — движок
   * лишь применяет цвет (Home зовёт при смене светлой/тёмной схемы). Прозрачный
   * инстанс (компаньон) — no-op: его фон остаётся alpha 0 поверх рабочего стола.
   */
  setBackgroundColor(color: THREE.ColorRepresentation): void {
    if (this.disposed || this.transparent) return;
    this.renderer.setClearColor(color, 1);
  }

  /**
   * Пауза/возобновление render-цикла — когда хост-страница скрыта (движок-синглтон
   * переживает навигацию). На паузе rAF снят полностью: ни CPU, ни GPU. Состояние
   * не сбрасывается; resume продолжает с того же места без скачка анимации.
   */
  setPaused(paused: boolean): void {
    if (this.disposed || this.paused === paused) return;
    this.paused = paused;
    if (paused) {
      this.stopIdleAnimation();
      this.interaction?.reset();
      this.body?.reset();
      cancelAnimationFrame(this.rafId);
      return;
    }
    // За время паузы хост Home мог переехать в другой контейнер.
    this.viewport.invalidate();
    // Сбросить накопленную за паузу дельту, чтобы рефлексы не «прыгнули».
    this.clock.getDelta();
    this.lastFrameTime = performance.now();
    // Шов паузы: окно замера FPS и sustain-таймер не должны пережить паузу.
    this.resetFpsMeasurement();
    this.animate();
  }

  /** Рендер-цикл на паузе (страница-хост скрыта)? Аватар при этом не виден. */
  isPaused(): boolean {
    return this.paused;
  }

  /**
   * Внешний держатель фокуса: пока взведён, замедление `render.idleWhenUnfocused`
   * НЕ применяется, даже если собственное окно движка без фокуса. Движок видит
   * только фокус СВОЕГО окна, а хост знает больше: фокус в другом окне того же
   * приложения (окно чата/approval) — пользователь по-прежнему
   * смотрит на аватар, ронять его до unfocusedFPS нельзя. Фокус сторонних
   * приложений держатель не взводит — оптимизация сохраняется.
   */
  setExternalFocusHold(on: boolean): void {
    if (this.externalFocusHold === on) return;
    this.externalFocusHold = on;
    // Шов как у возврата фокуса: окно замера FPS могло охватить тротлённый
    // период — судить по нему адаптивное качество нельзя.
    if (on) this.resetFpsMeasurement();
  }

  /**
   * Режим редактирования положения: drag по канвасу вращает модель (yaw/pitch),
   * колесо — масштабирует. Обработчики событийные и живут только пока режим
   * включён; рефлексы System 1 продолжают работать (модель остаётся «живой»).
   */
  setEditMode(enabled: boolean): void {
    if (this.disposed || this.editMode === enabled) return;
    this.editMode = enabled;
    if (enabled) this.stopIdleAnimation();

    const el = this.renderer.domElement;
    if (enabled) {
      el.addEventListener('pointerdown', this.handleEditPointerDown);
      el.addEventListener('pointermove', this.handleEditPointerMove);
      el.addEventListener('pointerup', this.handleEditPointerUp);
      el.addEventListener('pointercancel', this.handleEditPointerUp);
      // passive: false — wheel в режиме редактирования управляет масштабом,
      // прокрутку страницы надо гасить через preventDefault.
      el.addEventListener('wheel', this.handleEditWheel, { passive: false });
      // ПКМ занята перемещением по вертикали — контекстное меню гасим.
      el.addEventListener('contextmenu', this.handleEditContextMenu);
      el.style.cursor = 'grab';
    } else {
      this.detachEditListeners();
    }
  }

  private detachEditListeners(): void {
    const el = this.renderer.domElement;
    el.removeEventListener('pointerdown', this.handleEditPointerDown);
    el.removeEventListener('pointermove', this.handleEditPointerMove);
    el.removeEventListener('pointerup', this.handleEditPointerUp);
    el.removeEventListener('pointercancel', this.handleEditPointerUp);
    el.removeEventListener('wheel', this.handleEditWheel);
    el.removeEventListener('contextmenu', this.handleEditContextMenu);
    el.style.cursor = '';
    this.dragPointerId = null;
  }

  // Проекция userTransform: повороты/offsetY — в обёртку-группу (единственный
  // её писатель), масштаб — в камеру (applyCameraDolly). Scale модели НЕ трогаем
  // принципиально: спринг-физика волос/одежды кэширует мировые длины костей и
  // на масштабированной модели ломается (волосы «вздымаются»/ломаются).
  private applyUserTransform(): void {
    const root = this.refs.modelRoot;
    if (root) {
      root.rotation.set(this.userTransform.rotationX, this.userTransform.rotationY, 0);
      if (this.refs.basePivot) {
        root.position.copy(this.refs.basePivot);
        root.position.y += this.userTransform.offsetY;
      }
    }
    this.applyCameraDolly();
  }

  // Визуальный масштаб = докатка камеры вдоль луча «фокус → камера»:
  // scale 2 → камера вдвое ближе (модель крупнее), scale 0.5 → вдвое дальше.
  // База (cameraBasePosition/cameraFocus) выставляется авто-фреймингом.
  private applyCameraDolly(): void {
    if (!this.cameraFramed) return;
    this.camera.position
      .copy(this.cameraBasePosition)
      .sub(this.cameraFocus)
      .divideScalar(this.userTransform.scale)
      .add(this.cameraFocus);
    this.camera.lookAt(this.cameraFocus);
  }

  private readonly handleEditPointerDown = (e: PointerEvent): void => {
    // ЛКМ — вращение (с Shift — перемещение), ПКМ — перемещение по вертикали.
    if (e.button === 0) this.dragMode = e.shiftKey ? 'move' : 'rotate';
    else if (e.button === 2) this.dragMode = 'move';
    else return;
    this.dragPointerId = e.pointerId;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.renderer.domElement.setPointerCapture(e.pointerId);
    this.renderer.domElement.style.cursor = 'grabbing';
  };

  private readonly handleEditPointerMove = (e: PointerEvent): void => {
    if (this.dragPointerId !== e.pointerId) return;
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    if (this.dragMode === 'move') {
      // Перевод пикселей в ед. мира на дистанции до модели — модель следует за
      // курсором 1:1 (при moveSpeed = 1) независимо от размера окна и зума камеры.
      const root = this.refs.modelRoot;
      const dist = root ? this.camera.position.distanceTo(root.position) : 2;
      const fovY = THREE.MathUtils.degToRad(this.camera.fov);
      const viewportH = Math.max(1, this.renderer.domElement.clientHeight);
      const worldPerPixel = (2 * dist * Math.tan(fovY / 2)) / viewportH;
      this.setModelTransform({
        // Экранный Y растёт вниз, мировой — вверх.
        offsetY: this.userTransform.offsetY - dy * worldPerPixel * this.config.edit.moveSpeed,
      });
      return;
    }

    const speed = this.config.edit.rotateSpeed;
    this.setModelTransform({
      rotationY: this.userTransform.rotationY + dx * speed,
      rotationX: this.userTransform.rotationX + dy * speed,
    });
  };

  private readonly handleEditPointerUp = (e: PointerEvent): void => {
    if (this.dragPointerId !== e.pointerId) return;
    this.dragPointerId = null;
    const el = this.renderer.domElement;
    if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
    el.style.cursor = 'grab';
  };

  private readonly handleEditWheel = (e: WheelEvent): void => {
    e.preventDefault();
    // Экспоненциальный шаг: одинаковое «ощущение» зума на любом масштабе.
    const factor = Math.exp(-e.deltaY * this.config.edit.zoomSpeed);
    this.setModelTransform({ scale: this.userTransform.scale * factor });
  };

  private readonly handleEditContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  // ============================================
  // СВЕТ (риг превью-эталона)
  // ============================================
  private setupLighting(): void {
    const L = this.config.lighting;
    const C = L.colors;

    const ambient = new THREE.AmbientLight(C.ambient, L.ambient);
    this.scene.add(ambient);

    const hemi = new THREE.HemisphereLight(C.hemiSky, C.hemiGround, L.hemi);
    this.scene.add(hemi);

    // ГЛАВНЫЙ ключевой свет — спереди-сверху-справа, направление луча совпадает
    // с ключом генератора превью (позиция (0.5, 1.2, 1.5), целится в ноль).
    // Единственный кастер тени (орто shadow-камера по габаритам модели) — тени
    // по умолчанию выключены (render.shadows), настройка ниже спит до включения.
    const dirLight = new THREE.DirectionalLight(C.dir, L.dir);
    dirLight.position.set(0.5, 1.2, 1.5);
    dirLight.castShadow = this.config.render.shadows;
    dirLight.shadow.mapSize.set(this.config.render.shadowMapSize, this.config.render.shadowMapSize);
    dirLight.shadow.bias = -0.001;
    dirLight.shadow.camera.near = 0.01;
    dirLight.shadow.camera.far = 10;
    dirLight.shadow.camera.left = -2;
    dirLight.shadow.camera.right = 2;
    dirLight.shadow.camera.top = 3;
    dirLight.shadow.camera.bottom = -1;
    this.scene.add(dirLight);

    // Доп. верхний ключ — экс-SpotLight, теперь directional: ни конуса, ни
    // затухания по дистанции — покрытие ровное по всему телу при любом положении
    // модели. Позиция + таргет задают только направление луча. В превью-риге
    // по умолчанию выключен (lighting.keySpot = 0).
    const keyLight = new THREE.DirectionalLight(C.keySpot, L.keySpot);
    keyLight.position.set(0.3, 1.5, 1.2);
    keyLight.target.position.set(0, L.targetHeight, 0);
    this.scene.add(keyLight);
    this.scene.add(keyLight.target);

    // Мягкий заполняющий слева (экс-спот). Направление луча повторяет филл
    // генератора превью ((-0.8, 0.5, 0.8) в ноль) — выражено относительно общего
    // таргета, чтобы targetHeight продолжал рулить всеми лучами.
    const fillLight = new THREE.DirectionalLight(C.fill, L.fillSpot);
    fillLight.position.set(-0.8, L.targetHeight + 0.5, 0.8);
    fillLight.target.position.set(0, L.targetHeight, 0);
    this.scene.add(fillLight);
    this.scene.add(fillLight.target);

    // Контровой — зелёный акцент сзади (экс-спот)
    const rimLight = new THREE.DirectionalLight(C.rim, L.rimSpot);
    rimLight.position.set(-0.5, 1.0, -1.0);
    rimLight.target.position.set(0, L.targetHeight, 0);
    this.scene.add(rimLight);
    this.scene.add(rimLight.target);

    // Тусклый отскок снизу-спереди (экс-point)
    const bottomLight = new THREE.DirectionalLight(C.bottom, L.bottomFill);
    bottomLight.position.set(0, -0.5, 0.5);
    bottomLight.target.position.set(0, L.targetHeight, 0);
    this.scene.add(bottomLight);
    this.scene.add(bottomLight.target);
  }

  // ============================================
  // ЗАГРУЗКА МОДЕЛИ (только VRM)
  // ============================================
  async loadModel(urlOrFile: string | File): Promise<void> {
    if (this.disposed) return;
    const token = ++this.loadToken;
    this.idleBlocked = undefined;

    this.callbacks.onLoadStart?.();
    // Просадка FPS от стартующей загрузки не должна тянуться в замер adaptive
    // quality: без сброса lowFpsSince «переживал» загрузку (замер на loaded=false
    // приостановлен, а таймстамп жив) и первый же тяжёлый кадр после неё давал
    // мгновенное понижение качества.
    this.resetFpsMeasurement();
    this.removeCurrentModel();

    try {
      let gltf: GLTF;

      if (urlOrFile instanceof File) {
        // Загрузка из переданного/выбранного файла
        const arrayBuffer = await urlOrFile.arrayBuffer();
        gltf = await new Promise<GLTF>((resolve, reject) => {
          this.gltfLoader.parse(arrayBuffer, '', resolve, reject);
        });
      } else {
        // Загрузка по URL
        gltf = await new Promise<GLTF>((resolve, reject) => {
          this.gltfLoader.load(
            urlOrFile,
            resolve,
            (p) => {
              if (this.disposed || token !== this.loadToken) return;
              const pct = p.total ? Math.round((p.loaded / p.total) * 100) : null;
              this.callbacks.onLoadProgress?.(pct);
            },
            reject,
          );
        });
      }

      // Пока ждали сеть/парсинг, движок могли задиспозить или запустить новую
      // загрузку — тогда результат этой просто выбрасываем.
      if (this.disposed || token !== this.loadToken) {
        VRMUtils.deepDispose(gltf.scene);
        return;
      }

      const model = gltf.scene;
      const vrm = (gltf.userData as { vrm?: VRM }).vrm;

      // Поддерживаются только VRM-модели: всё без VRM-данных отклоняем.
      if (!vrm) {
        throw new Error('Unsupported model: only .vrm avatars are supported.');
      }

      this.refs.model = model;
      this.refs.vrm = vrm;
      VRMUtils.removeUnnecessaryVertices(model);
      // combineSkeletons вместо deprecated removeUnnecessaryJoints (удалят в
      // следующем мажоре three-vrm): объединяет скелеты skinned-мешей с общим
      // набором костей — матрицы костей считаются раз на группу, а не на меш.
      // Наши слои (рефлексы, VRMA, spring-кости) пишут в ноды костей и объединения
      // не замечают.
      VRMUtils.combineSkeletons(model);

      // Разворот VRM-модели (VRM0 смотрит в +Z, three.js — в -Z)
      VRMUtils.rotateVRM0(vrm);
      this.refineMaterials(model);

      // Объект целиком не логируем: в файл-лог (console-message → main)
      // объекты приезжают как «[object Object]», а инстанс VRM и в DevTools
      // неподъёмный. Имя — по версии меты (VRM1 `name`, VRM0 `title`).
      const loadedMeta = vrm.meta as Partial<{ metaVersion: string; name: string; title: string }>;
      console.log(
        `[AvatarEngine] VRM loaded: "${loadedMeta?.name ?? loadedMeta?.title ?? 'unnamed'}" (metaVersion ${loadedMeta?.metaVersion ?? '?'})`,
      );
      console.log(
        '[AvatarEngine] VRM expressions:',
        vrm.expressionManager?.expressions?.map((e) => e.expressionName),
      );
      // Полный список костей не дампим — это ~1 КБ на каждую загрузку модели в
      // файл-лог, а набор почти всегда стандартный: хватает количества.
      console.log(
        '[AvatarEngine] VRM humanoid bones:',
        Object.keys(vrm.humanoid?.humanBones || {}).length,
      );

      // Модель живёт внутри обёртки-группы: пользовательский transform (повороты/
      // масштаб режима редактирования) пишется в неё и не трогает ни transform
      // самой модели (rotateVRM0), ни кости (рефлексы System 1).
      const modelRoot = new THREE.Group();
      modelRoot.name = 'avatar-user-transform';
      modelRoot.add(model);
      this.scene.add(modelRoot);
      this.refs.modelRoot = modelRoot;

      // Прокси lookAt для VRMA-клипов: createVRMAnimationClip строит lookAt-трек
      // через него; создаём заранее с каноничным именем, иначе библиотека создаст
      // сама с warning'ом. Без lookAt у модели — просто нет и прокси.
      if (vrm.lookAt) {
        const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt);
        proxy.name = 'VRMLookAtQuaternionProxy';
        model.add(proxy);
        this.lookAtProxy = proxy;
      }

      vrm.update(0);

      // Обновляем матрицы до чтения мировых позиций
      model.updateMatrixWorld(true);

      this.cacheHumanoidRestPose();
      this.refs.armDropSign = this.detectArmDropSign();
      this.refs.leanSign = this.detectLeanSign();
      // Цели пальцев — после автокалибровки s (знаки сгиба зависят от чётности осей).
      this.buildHandPoseTargets();
      try {
        if (this.config.audio.lipSync === 'formants' && this.callbacks.readLipWeights) {
          const mouth = new MouthRig(vrm);
          if (mouth.supported) this.mouth = mouth;
        }
      } catch {
        console.warn('[AvatarEngine] Unsupported mouth rig');
      }
      try {
        this.body = this.callbacks.createBodyLayer?.(vrm.humanoid, model);
      } catch {
        console.warn('[AvatarEngine] Unsupported gesture rig');
      }
      try {
        this.interaction = this.callbacks.createInteractionLayer?.(vrm.humanoid, model);
      } catch {
        console.warn('[AvatarEngine] Unsupported interaction rig');
      }

      // Auto-frame camera (пока обёртка в identity — кадр по нейтральной модели)
      this.frameCamera(model);

      // Пивот пользовательского transform — центр bbox модели: вращение/масштаб
      // происходят «вокруг модели», а не вокруг её ног (origin сцены). Сдвиги
      // взаимно компенсируются → при identity-transform мир не меняется.
      const pivot = new THREE.Box3().setFromObject(model).getCenter(new THREE.Vector3());
      this.refs.basePivot = pivot.clone();
      model.position.sub(pivot);
      this.applyUserTransform();

      // Настройка теней (при выключенных тенях мешам ничего не выставляется)
      model.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          child.castShadow = this.config.render.shadows;
          child.receiveShadow = this.config.render.shadows;
          child.frustumCulled = false;
        }
      });

      this.state.loaded = true;
      this.state.nextBlink = performance.now() + 1000 + Math.random() * 2000;
      // Грейс adaptive quality: первые секунды после загрузки — прогрев
      // (компиляция шейдеров, аплоад текстур в GPU), честная, но ВРЕМЕННАЯ
      // просадка FPS. Судить по ней «железо не тянет» нельзя.
      this.adaptiveGraceUntil = performance.now() + this.config.render.adaptiveGraceSec * 1000;
      // «Тихий» дрейф головы — с нейтрали (первый ретаргет через полный интервал).
      this.resetHeadIdleDrift();

      this.callbacks.onLoaded?.();

      console.log('[AvatarEngine] All systems nominal. System 1 ACTIVE.');
    } catch (err) {
      if (this.disposed || token !== this.loadToken) return;
      const error = err instanceof Error ? err : new Error(String(err));
      console.error('[AvatarEngine] Model load failed:', error);
      this.callbacks.onLoadError?.(error);
      throw error;
    }
  }

  private removeCurrentModel(): void {
    // Клип-слой жёстко сбрасывается (без фейдов/восстановлений — модель уходит
    // целиком); кэш vrmaCache переживает, клип пересоздастся под новую модель.
    this.interaction?.reset();
    this.interaction = undefined;
    this.body?.dispose();
    this.body = undefined;
    this.mouth?.reset();
    this.mouth = undefined;
    this.usingFormants = false;
    this.teardownClipLayer();
    if (this.refs.model) {
      if (this.refs.vrm) VRMUtils.deepDispose(this.refs.model);
      this.refs.model = null;
      this.refs.vrm = null;
      this.refs.humanoidRestPose = {};
      this.refs.handPoseTargets = [];
    }
    if (this.refs.modelRoot) {
      this.scene.remove(this.refs.modelRoot);
      this.refs.modelRoot = null;
      this.refs.basePivot = null;
    }
    // База камеры пересчитается фреймингом следующей модели.
    this.cameraFramed = false;
    // Сброс покадрового состояния (поза/огибающие/таймеры) перед новой моделью.
    this.state = createInitialState();
  }

  private getHumanoidBoneNode(...boneNames: string[]): THREE.Object3D | null {
    const humanoid = this.refs.vrm?.humanoid;
    if (!humanoid) return null;

    for (const boneName of boneNames) {
      const normalizedNode = humanoid.getNormalizedBoneNode(boneName as VRMHumanBoneName);
      if (normalizedNode) return normalizedNode;

      const rawNode = humanoid.getRawBoneNode(boneName as VRMHumanBoneName);
      if (rawNode) return rawNode;
    }

    return null;
  }

  private cacheHumanoidRestPose(): void {
    this.refs.humanoidRestPose = {};
    if (!this.refs.vrm?.humanoid) return;

    for (const boneName of HUMANOID_REST_BONES) {
      const node = this.getHumanoidBoneNode(boneName);
      if (!node) continue;

      this.refs.humanoidRestPose[boneName] = {
        position: node.position.clone(),
        quaternion: node.quaternion.clone(),
        scale: node.scale.clone(),
      };
    }
  }

  // Автоопределение: какой знак поворота по Z опускает leftUpperArm ВНИЗ.
  // Делает малый тестовый поворот (+Z), меряет, опустился ли локоть, запоминает знак.
  private detectArmDropSign(): number {
    const upperArm = this.getHumanoidBoneNode('leftUpperArm');
    const lowerArm = this.getHumanoidBoneNode('leftLowerArm');

    if (!upperArm || !lowerArm || !this.refs.model) {
      console.warn('[AvatarEngine] Cannot detect arm drop sign — bones missing. Defaulting to +1.');
      return 1;
    }

    // Базовый мировой Y локтя в текущей T-позе
    this.refs.model.updateMatrixWorld(true);
    const baseline = new THREE.Vector3();
    lowerArm.getWorldPosition(baseline);

    // Малый тестовый поворот leftUpperArm по +Z
    const savedQuat = upperArm.quaternion.clone();
    const testQuat = new THREE.Quaternion();
    testQuat.setFromEuler(new THREE.Euler(0, 0, 0.4, 'XYZ'));
    upperArm.quaternion.multiply(testQuat);
    upperArm.updateMatrixWorld(true);

    const afterTest = new THREE.Vector3();
    lowerArm.getWorldPosition(afterTest);

    // Возврат исходного поворота
    upperArm.quaternion.copy(savedQuat);
    upperArm.updateMatrixWorld(true);

    // +Z опустил локоть ВНИЗ (Y меньше) → знак +1, иначе -1
    const sign = afterTest.y < baseline.y ? 1 : -1;
    console.log(
      `[AvatarEngine] Arm drop sign auto-detected: ${sign > 0 ? '+1 (VRM0/rotated)' : '-1 (VRM1/native)'}`,
      `deltaY=${(afterTest.y - baseline.y).toFixed(4)}`,
    );
    return sign;
  }

  // Автоопределение: какой знак поворота spine по X (pitch) наклоняет корпус
  // ВПЕРЁД (к камере — после rotateVRM0 она кадрирует модель из мирового +Z).
  // Делает тестовый поворот spine на +X и меряет, сдвинулась ли голова к +Z;
  // знак запоминается, чтобы реакция «слушаю» всегда наклоняла К собеседнику,
  // а не от него — одинаково для VRM0/VRM1.
  private detectLeanSign(): number {
    const spine = this.getHumanoidBoneNode('spine');
    const head = this.getHumanoidBoneNode('head');
    if (!spine || !head || !this.refs.model) {
      console.warn('[AvatarEngine] Cannot detect lean sign — bones missing. Defaulting to +1.');
      return 1;
    }

    this.refs.model.updateMatrixWorld(true);
    const before = new THREE.Vector3();
    head.getWorldPosition(before);

    const saved = spine.quaternion.clone();
    const testQuat = new THREE.Quaternion();
    testQuat.setFromEuler(new THREE.Euler(0.3, 0, 0, 'XYZ'));
    spine.quaternion.multiply(testQuat);
    spine.updateMatrixWorld(true);

    const after = new THREE.Vector3();
    head.getWorldPosition(after);

    spine.quaternion.copy(saved);
    spine.updateMatrixWorld(true);

    // +X сдвинул голову к камере (мировой +Z) → +1 наклоняет вперёд; иначе -1.
    const sign = after.z > before.z ? 1 : -1;
    console.log(
      `[AvatarEngine] Lean-forward sign auto-detected: ${sign > 0 ? '+1' : '-1'}`,
      `deltaZ=${(after.z - before.z).toFixed(4)}`,
    );
    return sign;
  }

  // Предрасчёт целей расслабленной кисти — один раз при загрузке модели,
  // ПОСЛЕ кэша rest-позы и автокалибровки s (detectArmDropSign). Опора на нормализованный
  // риг three-vrm: в rest у костей единичный поворот, локальные оси = мировые оси
  // raw-модели, а позиция ребёнка = направление кости. На четырёх проверенных ригах
  // (три VRM 0.x и один VRM 1.0) пальцы направлены вдоль ±X, ладонь — вниз (−Y).
  // Большой палец лежит в плоскости ладони под углом около 40° вперёд.
  // Отсюда оси и знаки вращения:
  //   запястье      — X (ось предплечья: локальный X кисти после поворотов родителей),
  //                   знак -s: та же чётность, что у forearmTwist; для обеих рук один
  //                   знак даёт зеркальную пронацию (как и forearmTwist);
  //   сгиб пальцев  — Z, знак s·h (s — чётность X/Z-осей VRM0/VRM1, h — зеркало рук:
  //                   левая +1 / правая -1), ровно как drop рук в updateIdlePose;
  //   веер          — Y, знак -h (Y-повороты от чётности не зависят, «+» = к большому);
  //   большой палец — приведение пясти И сгиб фаланг вокруг Y (знак h, к пальцам):
  //                   у VRoid-ригов подушечка большого пальца смотрит на центр ладони.
  //                   Ось сгиба перпендикулярна ладони, и палец сгибается в её плоскости.
  //                   Вращение вокруг оси в плоскости ладони выворачивает сустав вбок.
  // Кости, которых нет у модели, пропускаются (кисть без пальцев — no-op).
  // ⚠️ Допущение «ладонь вниз в T-позе» — то же, на котором стоит пронация
  // forearmTwist; на риге с ладонями вперёд сгиб ушёл бы вбок — слой выключается конфигом.
  private buildHandPoseTargets(): void {
    this.refs.handPoseTargets = [];
    const cfg = this.config.idle.hands;
    if (!cfg.enabled || !this.refs.vrm?.humanoid) return;

    const s = this.refs.armDropSign;
    const targets = this.refs.handPoseTargets;
    const push = (boneName: string, delta: THREE.Quaternion): void => {
      const node = this.getHumanoidBoneNode(boneName);
      if (node) targets.push({ node, target: node.quaternion.clone().multiply(delta) });
    };

    for (const [side, h] of [
      ['left', 1],
      ['right', -1],
    ] as const) {
      // Запястье: доворот кисти вокруг оси предплечья (тыл кисти к камере).
      if (cfg.wristPronation !== 0) {
        tempQuatA.setFromAxisAngle(AXIS_X, -s * cfg.wristPronation);
        push(`${side}Hand`, tempQuatA);
      }

      // Четыре пальца: сгиб по всем фалангам, веер — только у основания.
      for (const finger of FINGER_NAMES) {
        const scale = cfg.curlByFinger[finger];
        const cap = finger.charAt(0).toUpperCase() + finger.slice(1);
        const joints = [
          ['Proximal', cfg.curl.proximal],
          ['Intermediate', cfg.curl.intermediate],
          ['Distal', cfg.curl.distal],
        ] as const;
        for (const [joint, curl] of joints) {
          tempQuatA.setFromAxisAngle(AXIS_Z, s * h * curl * scale);
          if (joint === 'Proximal') {
            tempQuatB.setFromAxisAngle(AXIS_Y, -h * cfg.spread[finger]);
            tempQuatA.premultiply(tempQuatB); // веер поверх сгиба
          }
          push(`${side}${cap}${joint}`, tempQuatA);
        }
      }

      // Большой палец: все три сустава — вокруг нормали ладони, к пальцам (см. шапку).
      // Y-поворот не меняет Y детей, так что углы просто складываются вдоль цепочки —
      // палец получается плавно изогнутым, а не повёрнутым целиком.
      const thumbJoints = [
        ['Metacarpal', cfg.thumb.adduct],
        ['Proximal', cfg.thumb.curl.proximal],
        ['Distal', cfg.thumb.curl.distal],
      ] as const;
      for (const [joint, angle] of thumbJoints) {
        tempQuatA.setFromAxisAngle(AXIS_Y, h * angle);
        push(`${side}Thumb${joint}`, tempQuatA);
      }
    }
  }

  private slerpHumanoidBoneRotation(boneName: string, x = 0, y = 0, z = 0, alpha = 0.08): void {
    const node = this.getHumanoidBoneNode(boneName);
    const restPose = this.refs.humanoidRestPose[boneName];
    if (!node || !restPose) return;

    tempEuler.set(x, y, z, 'XYZ');
    tempQuatB.setFromEuler(tempEuler);
    tempQuatA.copy(restPose.quaternion).multiply(tempQuatB);
    node.quaternion.slerp(tempQuatA, this.perFrame(alpha));
  }

  private lerpHumanoidBonePosition(boneName: string, x = 0, y = 0, z = 0, alpha = 0.05): void {
    const node = this.getHumanoidBoneNode(boneName);
    const restPose = this.refs.humanoidRestPose[boneName];
    if (!node || !restPose) return;

    const k = this.perFrame(alpha);
    node.position.x = THREE.MathUtils.lerp(node.position.x, restPose.position.x + x, k);
    node.position.y = THREE.MathUtils.lerp(node.position.y, restPose.position.y + y, k);
    node.position.z = THREE.MathUtils.lerp(node.position.z, restPose.position.z + z, k);
  }

  // Жёстко ставит кость в rest-позу + дельта-вращение (XYZ-эйлер). Для костей,
  // которые НИКТО не пишет (head/neck/eyes): каждый кадр перезаякоривается к rest,
  // так что при нулевой дельте кость точно в rest. Дельта меняется плавно →
  // движение гладкое без отдельного slerp. НЕ использовать для костей, которые
  // пишет кто-то ещё (накопления нет только потому, что мы каждый кадр копируем
  // rest заново).
  private setBoneRotationFromRest(boneName: string, x = 0, y = 0, z = 0): void {
    const node = this.getHumanoidBoneNode(boneName);
    const restPose = this.refs.humanoidRestPose[boneName];
    if (!node || !restPose) return;

    tempEuler.set(x, y, z, 'XYZ');
    tempQuatB.setFromEuler(tempEuler);
    node.quaternion.copy(restPose.quaternion).multiply(tempQuatB);
  }

  // ============================================
  // АВТОКАДРИРОВАНИЕ КАМЕРЫ
  // ============================================
  private frameCamera(model: THREE.Group): void {
    model.updateMatrixWorld(true);

    const box = new THREE.Box3().setFromObject(model);
    const center = box.getCenter(tempVecA);
    const size = box.getSize(tempVecB);
    const focusPoint = tempVecC.set(center.x, center.y + size.y * 0.18, center.z);

    let bustHeight = Math.max(size.y * 0.26, 0.32);
    let bustWidth = Math.max(size.x * 0.22, 0.24);

    const headNode = this.getHumanoidBoneNode('head');
    const chestNode = this.getHumanoidBoneNode('upperChest', 'chest', 'spine');

    if (headNode) {
      headNode.getWorldPosition(tempVecD);

      if (chestNode) {
        chestNode.getWorldPosition(tempVecE);
        focusPoint.copy(tempVecE).lerp(tempVecD, 0.68);
        bustHeight = Math.max(tempVecD.distanceTo(tempVecE) * 1.75, bustHeight);
      } else {
        focusPoint.copy(tempVecD);
        focusPoint.y -= Math.max(size.y * 0.05, 0.03);
      }

      const leftShoulder = this.getHumanoidBoneNode('leftShoulder', 'leftUpperArm');
      const rightShoulder = this.getHumanoidBoneNode('rightShoulder', 'rightUpperArm');
      if (leftShoulder && rightShoulder) {
        leftShoulder.getWorldPosition(tempVecA);
        rightShoulder.getWorldPosition(tempVecE);
        bustWidth = Math.max(tempVecA.distanceTo(tempVecE) * 1.3, bustHeight * 0.85, bustWidth);
      } else {
        bustWidth = Math.max(bustHeight * 0.82, bustWidth);
      }
    }

    const halfFovY = THREE.MathUtils.degToRad(this.camera.fov) * 0.5;
    const halfFovX = Math.atan(Math.tan(halfFovY) * this.camera.aspect);
    const distY = (bustHeight * 0.5) / Math.tan(halfFovY);
    const distX = (bustWidth * 0.5) / Math.tan(halfFovX);
    // Оставляем запас вокруг аватара и ограничиваем расстояние до камеры.
    const dist = THREE.MathUtils.clamp(Math.max(distY, distX) * 2.2, 0.8, 5.0);

    model.getWorldQuaternion(tempQuatA);
    tempVecA.set(0, 0, 1).applyQuaternion(tempQuatA).normalize();
    if (tempVecA.z < 0.25) {
      tempVecA.set(0, 0, 1);
    }

    this.camera.position
      .copy(focusPoint)
      .addScaledVector(tempVecA, dist)
      .addScaledVector(WORLD_UP, bustHeight * 0.05);
    this.camera.lookAt(focusPoint);
    this.camera.near = this.config.camera.near;
    this.camera.far = Math.max(this.config.camera.far, dist + size.length() * 2);
    this.camera.updateProjectionMatrix();

    // База для пользовательского масштаба (докатка камеры) — поверх неё
    // applyCameraDolly смещает камеру вдоль луча взгляда.
    this.cameraBasePosition.copy(this.camera.position);
    this.cameraFocus.copy(focusPoint);
    const firstFraming = !this.cameraFramed;
    this.cameraFramed = true;
    this.applyCameraDolly();

    // Лог — только первое кадрирование после загрузки модели: фрейминг повторяется
    // на каждый resize, и при ресайзе окна компаньона строки шли потоком.
    if (!firstFraming) return;
    // Строкой, не объектом — иначе в файл-логе будет «[object Object]».
    console.log(
      `[AvatarEngine] Camera bust-shot: dist=${dist.toFixed(3)} focus=[${focusPoint
        .toArray()
        .map((v) => v.toFixed(3))
        .join(', ')}]`,
    );
  }

  // ============================================
  // АУДИО (чтение признаков для липсинка)
  // ============================================
  // Из одного буфера анализатора получаем уровень речи по RMS и яркость
  // по частоте пересечений нуля. Сохраняем эти признаки и при формантном
  // липсинке для речевых движений и перехода к резервному расчёту рта.
  private readAudioFeatures(dt: number): { level: number; brightness: number } {
    const data = this.audio.getTimeDomainData();
    const cfg = this.config.audio;
    const v = cfg.vowels;
    if (!data || data.length === 0) return { level: 0, brightness: 0.5 };
    let sum = 0;
    let crossings = 0;
    let prevAbove = data[0] >= 128;
    for (let i = 0; i < data.length; i++) {
      const n = (data[i] - 128) / 128;
      sum += n * n;
      const above = data[i] >= 128;
      if (above !== prevAbove) crossings++;
      prevAbove = above;
    }
    const rms = Math.sqrt(sum / data.length);
    const zcr = crossings / data.length;
    const brightness = THREE.MathUtils.clamp((zcr - v.zcrDark) / (v.zcrBright - v.zcrDark), 0, 1);

    if (!cfg.agc.enabled) {
      // Легаси-путь: абсолютный гейт и множитель (тюнились под громкость ElevenLabs).
      if (rms < cfg.noiseGate) return { level: 0, brightness };
      return { level: Math.min(rms * cfg.jawMultiplier, cfg.jawMax), brightness };
    }

    // AGC: бегущий пик RMS — атака мгновенная, спад экспоненциальный по dt.
    // Пол пика не даёт тишине/шуму раздуться нормализацией; в паузах между
    // ходами пик спадает к полу, первый громкий слог взводит его заново.
    const a = cfg.agc;
    this.state.agcPeak = Math.max(
      rms,
      a.peakFloor,
      this.state.agcPeak * Math.exp(-dt / a.decayTau),
    );
    const norm = rms / this.state.agcPeak;
    if (norm < a.gateRatio) return { level: 0, brightness };
    return { level: Math.min(norm * a.levelScale, cfg.jawMax), brightness };
  }

  // ============================================
  // РЕФЛЕКСЫ
  // ============================================

  // --- Хелперы VRM-выражений ---
  private setVRMExpression(name: string, value: number): void {
    if (!this.refs.vrm?.expressionManager) return;
    this.refs.vrm.expressionManager.setValue(name, THREE.MathUtils.clamp(value, 0, 1));
  }

  private getVRMExpression(name: string): number {
    if (!this.refs.vrm?.expressionManager) return 0;
    return this.refs.vrm.expressionManager.getValue(name) || 0;
  }

  // Есть ли у модели именованное выражение (имена различаются между VRM).
  private hasVRMExpression(name: string): boolean {
    const manager = this.refs.vrm?.expressionManager;
    if (!manager) return false;
    return manager.expressions.some((e) => e.expressionName === name);
  }

  // --- Липсинк: звук → челюсть/формы рта ---
  private updateJaw(dt: number): void {
    const cfg = this.config.audio;
    const features = this.readAudioFeatures(dt);
    let rawLevel = features.level;

    // Имитируем движение только для источника, который сообщает о речи
    // без доступного звука. При реальном TTS в паузах рот должен закрываться.
    if (this.audio.isSpeaking() && !this.audio.isRealAudio() && rawLevel < 0.01) {
      rawLevel = Math.random() > 0.3 ? Math.random() * 0.5 * cfg.jawMultiplier : 0.0;
    }

    const sf = rawLevel > this.state.smoothAudioLevel ? cfg.smoothingUp : cfg.smoothingDown;
    this.state.smoothAudioLevel = THREE.MathUtils.lerp(
      this.state.smoothAudioLevel,
      rawLevel,
      this.perFrame(sf),
    );
    this.state.audioLevel = this.state.smoothAudioLevel;
    const mouth = this.state.audioLevel;

    // Смешение форм рта по «яркости» звука (audio.vowels). Формы резолвятся
    // каждый кадр (дёшево — короткий список выражений); значения пишутся
    // БЕЗУСЛОВНО (и нули), чтобы вес не защёлкивался при смене полосы.
    const v = cfg.vowels;
    const bright = v.enabled ? v.brightShapes.find((n) => this.hasVRMExpression(n)) : undefined;
    const dark = v.enabled ? v.darkShapes.find((n) => this.hasVRMExpression(n)) : undefined;

    // Сглаженная яркость → веса трёх полос (smoothstep, сумма = 1). Отсутствующая
    // у модели полоса отдаёт свой вес середине ('aa').
    this.state.mouthBrightness = THREE.MathUtils.lerp(
      this.state.mouthBrightness,
      features.brightness,
      this.perFrame(v.smoothing),
    );
    // Огибающая и яркость System 1 продолжают обновляться и при формантах.
    // Без актуальной дорожки возвращаем прежний расчёт, сбрасывая челюсть и лишние формы.
    const weights =
      this.mouth && !this.editMode && cfg.lipSync === 'formants'
        ? this.callbacks.readLipWeights?.(this.audio)
        : null;
    if (weights && this.mouth) {
      if (!this.usingFormants) {
        for (const name of ['aa', 'ih', 'ou', 'ee', 'oh']) this.setVRMExpression(name, 0);
      }
      this.usingFormants = true;
      this.mouth.apply(weights);
      return;
    }
    if (this.usingFormants) {
      this.usingFormants = false;
      this.mouth?.reset();
    }

    if (!bright && !dark) {
      // Фолбэк — прежнее поведение: одна 'aa' + 'oh'-акцент на громком.
      this.setVRMExpression('aa', mouth * v.aaAmount);
      if (mouth > 0.15) this.setVRMExpression('oh', mouth * 0.4);
      else this.setVRMExpression('oh', 0);
      return;
    }

    const b = this.state.mouthBrightness;
    // Полосы стыкуются в 0.5 (без широкой «чистой середины»): боковые формы
    // включаются рано и работают в бо́льшей части спектра — с узкими полосами
    // они были едва различимы. 'aa' при этом жив за счёт baseAaShare.
    const wBright = bright ? THREE.MathUtils.smoothstep(b, 0.5, 0.75) : 0;
    const wDark = dark ? 1 - THREE.MathUtils.smoothstep(b, 0.25, 0.5) : 0;
    const wMid = 1 - wBright - wDark;

    // 'aa' получает свою полосу + подмес от боковых (baseAaShare): боковые формы
    // раскрывают рот слабее, без подмеса артикуляция мельчает.
    const aaWeight = wMid + (wBright + wDark) * v.baseAaShare;
    this.setVRMExpression('aa', mouth * aaWeight * v.aaAmount);
    if (bright) this.setVRMExpression(bright, mouth * wBright * v.brightAmount);
    if (dark) this.setVRMExpression(dark, mouth * wDark * v.darkAmount);
  }

  // --- Моргание ---
  private updateBlink(now: number): void {
    const cfg = this.config.blink;
    const state = this.state;

    // Привязка к речи: моргнуть в начале реплики (фронт isSpeaking) и чаще моргать,
    // пока идёт речь. wasSpeaking хранит прошлое состояние для детекта фронта.
    const isSpk = this.audio.isSpeaking();
    if (cfg.speechCoupling && isSpk && !state.wasSpeaking && state.blinkPhase === 'idle') {
      state.nextBlink = now; // мгновенно запустить моргание на старте реплики
    }
    state.wasSpeaking = isSpk;
    const speakingBlink = cfg.speechCoupling && isSpk;

    // Моргание в момент, когда заговорил ЮЗЕР (флаг ставит updateListeningReaction).
    if (state.listenBlinkPending && state.blinkPhase === 'idle') {
      state.nextBlink = now;
      state.listenBlinkPending = false;
    }

    if (state.blinkPhase === 'idle' && now >= state.nextBlink) {
      state.blinkPhase = 'closing';
      state.blinkStart = now;
      state.isDoubleBlink = Math.random() < cfg.doubleBlinkChance;
      state.doubleBlinkDone = false;
    }

    if (state.blinkPhase === 'closing') {
      const t = Math.min((now - state.blinkStart) / (cfg.duration * 0.4), 1);
      state.blinkWeight = t * t;
      if (t >= 1) {
        state.blinkPhase = 'opening';
        state.blinkStart = now;
      }
    }

    if (state.blinkPhase === 'opening') {
      const t = Math.min((now - state.blinkStart) / (cfg.duration * 0.6), 1);
      state.blinkWeight = 1 - t * (2 - t);
      if (t >= 1) {
        if (state.isDoubleBlink && !state.doubleBlinkDone) {
          state.doubleBlinkDone = true;
          state.blinkPhase = 'closing';
          state.blinkStart = now + 80;
        } else {
          state.blinkPhase = 'idle';
          state.blinkWeight = 0;
          const minI = speakingBlink ? cfg.speakingMinInterval : cfg.minInterval;
          const maxI = speakingBlink ? cfg.speakingMaxInterval : cfg.maxInterval;
          state.nextBlink = now + minI + Math.random() * (maxI - minI);
        }
      }
    }

    this.setVRMExpression('blink', state.blinkWeight);
  }

  // --- Дыхание ---
  private updateBreathing(dt: number): void {
    const state = this.state;
    state.breathTime += dt;
    const cfg = this.config.breathing;
    state.breathCycle = Math.sin(state.breathTime * Math.PI * 2 * cfg.frequency);
    const breathCycle = state.breathCycle;

    if (this.refs.vrm?.humanoid) {
      const chestBoneName = this.refs.humanoidRestPose.upperChest
        ? 'upperChest'
        : this.refs.humanoidRestPose.chest
          ? 'chest'
          : null;
      if (chestBoneName) {
        const chest = this.getHumanoidBoneNode(chestBoneName);
        const chestRestPose = this.refs.humanoidRestPose[chestBoneName];
        // breathCycle * rotAmplitude — дыхание; + speechChestPitch — речевая подача
        // груди (0 в тишине). Единственный писатель этой кости → без накопления.
        this.slerpHumanoidBoneRotation(
          chestBoneName,
          breathCycle * cfg.rotAmplitude + state.speechChestPitch,
          0,
          0,
          0.05,
        );

        if (chest && chestRestPose) {
          const scaleTarget = 1 + breathCycle * cfg.scaleAmplitude;
          chest.scale.x = THREE.MathUtils.lerp(
            chest.scale.x,
            chestRestPose.scale.x * scaleTarget,
            this.perFrame(0.05),
          );
          chest.scale.y = THREE.MathUtils.lerp(
            chest.scale.y,
            chestRestPose.scale.y * scaleTarget,
            this.perFrame(0.05),
          );
          chest.scale.z = THREE.MathUtils.lerp(
            chest.scale.z,
            chestRestPose.scale.z * scaleTarget,
            this.perFrame(0.05),
          );
        }
      }
    }
  }

  // --- Микровыражения ---
  private updateMicroExpressions(dt: number): void {
    this.state.microExpressionTime += dt;
    const t = this.state.microExpressionTime;

    // Сбрасываем выражения, которыми управляют речевой/слушающий слои через max
    // (happy/surprised). Их никто не пишет абсолютно, поэтому без сброса значение
    // «защёлкивается» на пике и не спадает. Делаем это ДО speech/listen (порядок в
    // animate), чтобы их max-комбинация строилась заново каждый кадр. 'relaxed' не
    // сбрасываем — его абсолютно задаёт строка ниже.
    if (this.hasVRMExpression('happy')) this.setVRMExpression('happy', 0);
    if (this.hasVRMExpression('surprised')) this.setVRMExpression('surprised', 0);

    // Едва заметное микровыражение relaxed/happy
    const wave = Math.sin(t * 0.3) * 0.5 + Math.sin(t * 0.8 + 1) * 0.5;
    const weight = Math.max(0, wave) * 0.08;
    this.setVRMExpression('relaxed', weight);
  }

  // --- Процедурная поза покоя ---
  private updateIdlePose(dt: number): void {
    if (!this.refs.vrm?.humanoid) return;

    const state = this.state;
    state.idleTime += dt;

    const cfg = this.config.idle;
    const listenCfg = this.config.listen;
    const breathLift = Math.max(0, state.breathCycle);
    // «Замирание тела» во время слушания: чуть гасим покачивание (но не дыхание),
    // делая позу более сосредоточенной. damp=1 в простое, (1-stillness) при слушании.
    const damp = 1 - (listenCfg.enabled ? listenCfg.stillness * state.listenEnv : 0);
    const sway = Math.sin(state.idleTime * Math.PI * 2 * cfg.swayFrequency) * damp;
    const swaySecondary =
      Math.sin(state.idleTime * Math.PI * 2 * cfg.swayFrequencySecondary + 0.8) * damp;
    const armSwing = sway * cfg.armSwingAmplitude;
    const shoulderBreath = breathLift * this.config.breathing.shoulderAmplitude;
    const lerpSpeed = this.perFrame(cfg.poseLerpSpeed);

    // ── ПРЯМАЯ КВАТЕРНИОННАЯ МАТЕМАТИКА РУК ────────────────────
    // В НОРМАЛИЗОВАННОМ пространстве VRM1 руки T-позы направлены вдоль
    // ЛОКАЛЬНОГО +X (левая) / -X (правая).
    // Опустить левую руку → поворот вокруг Z на -(π/2 - dropGap),
    // опустить правую → поворот вокруг Z на +(π/2 - dropGap).
    // Композиция: сперва вынос вперёд (вокруг X), затем опускание (вокруг Z) —
    // ПОРЯДОК ВАЖЕН.
    // Вся анатомия позы (отступ от вертикали, вынос вперёд, твисты, локоть) — в
    // config.idle.arms; здесь только применение.

    const arms = cfg.arms;
    const forwardTilt = arms.forwardTilt + breathLift * 0.015;
    // Автокалиброванный знак s — это ЧЁТНОСТЬ локальных осей нормализованных
    // костей, а не только «какой Z опускает руку»: у VRM0-повёрнутых (rotateVRM0,
    // 180° вокруг Y) и VRM1-нативных моделей оси X и Z противоположны (сопряжение
    // разворотом вокруг Y меняет знак X- и Z-компонент эйлера; Y-компонент — нет).
    // Поэтому s умножается на ВСЕ X- и Z-члены слоя рук/плеч (forwardTilt,
    // forearmTwist, drop, наклон плеч), иначе на VRM1 руки уходят назад за спину,
    // а запястье поворачивается в противоположную сторону.
    // Значения тюнились на VRM0 (s=+1) — это базовая чётность.
    const s = this.refs.armDropSign;
    const DROP_L = s * (Math.PI / 2 - arms.dropGap); // опускает ЛЕВУЮ руку вниз
    const DROP_R = -s * (Math.PI / 2 - arms.dropGap); // опускает ПРАВУЮ руку вниз

    tempEuler.set(
      s * forwardTilt,
      -arms.upperTwist + swaySecondary * 0.02,
      DROP_L + s * armSwing,
      'XYZ',
    );
    _armTargetL.setFromEuler(tempEuler);

    tempEuler.set(
      s * forwardTilt,
      arms.upperTwist - swaySecondary * 0.02,
      DROP_R - s * armSwing,
      'XYZ',
    );
    _armTargetR.setFromEuler(tempEuler);

    const leftUpperArm = this.getHumanoidBoneNode('leftUpperArm');
    const rightUpperArm = this.getHumanoidBoneNode('rightUpperArm');
    if (leftUpperArm) leftUpperArm.quaternion.slerp(_armTargetL, lerpSpeed);
    if (rightUpperArm) rightUpperArm.quaternion.slerp(_armTargetR, lerpSpeed);

    // Lower arms: X — твист предплечья (крутит ладонь), Y — сгиб локтя.
    tempEuler.set(s * (arms.forearmTwist + armSwing * 0.2), -arms.elbowBend, 0, 'XYZ');
    _lowerArmTargetL.setFromEuler(tempEuler);
    tempEuler.set(s * (arms.forearmTwist - armSwing * 0.2), arms.elbowBend, 0, 'XYZ');
    _lowerArmTargetR.setFromEuler(tempEuler);

    const leftLowerArm = this.getHumanoidBoneNode('leftLowerArm');
    const rightLowerArm = this.getHumanoidBoneNode('rightLowerArm');
    if (leftLowerArm) leftLowerArm.quaternion.slerp(_lowerArmTargetL, lerpSpeed);
    if (rightLowerArm) rightLowerArm.quaternion.slerp(_lowerArmTargetR, lerpSpeed);

    // В покое угол плеч по Z равен нулю, на вдохе плечи слегка опускаются.
    tempEuler.set(s * 0.03, swaySecondary * 0.01, s * shoulderBreath, 'XYZ');
    _shoulderTargetL.setFromEuler(tempEuler);
    tempEuler.set(s * 0.03, -swaySecondary * 0.01, -s * shoulderBreath, 'XYZ');
    _shoulderTargetR.setFromEuler(tempEuler);

    const leftShoulder = this.getHumanoidBoneNode('leftShoulder');
    const rightShoulder = this.getHumanoidBoneNode('rightShoulder');
    if (leftShoulder) leftShoulder.quaternion.slerp(_shoulderTargetL, lerpSpeed);
    if (rightShoulder) rightShoulder.quaternion.slerp(_shoulderTargetR, lerpSpeed);

    // ── ПОКАЧИВАНИЕ КОРПУСА ─────────────────────────────────────
    // При lockLegs гасим ГОРИЗОНТАЛЬНЫЙ сдвиг таза (idle + речевой перенос веса):
    // ноги зафиксированы, и боковая трансляция hips ехала бы всей моделью вбок
    // («скольжение»). Покачивание верха остаётся за счёт поворота таза/позвоночника
    // ниже (корпус качается вокруг неподвижного таза). Вертикальный микро-бобинг
    // оставляем — он не читается как боковое скольжение и добавляет живости.
    const hipsOffsetX = cfg.lockLegs ? 0 : sway * cfg.hipsSwayAmplitude;
    const hipsOffsetY = -Math.abs(sway) * cfg.hipsBobAmplitude;
    const hipsOffsetZ = cfg.lockLegs ? 0 : swaySecondary * cfg.hipsSwayAmplitude * 0.15;
    const hipsShiftX = cfg.lockLegs ? 0 : state.speechHipsX;

    // hipsOffsetX — idle-сдвиг; + hipsShiftX — боковой перенос веса во время речи
    // (0 в тишине). hips позицию пишет только этот lerp → без накопления.
    this.lerpHumanoidBonePosition('hips', hipsOffsetX + hipsShiftX, hipsOffsetY, hipsOffsetZ, 0.04);
    this.slerpHumanoidBoneRotation('hips', 0, sway * 0.025, sway * 0.018, 0.045);
    // К idle-цели позвоночника добавляются речевые покачивания (state.speechSpine*,
    // нули в тишине). spine пишет только этот slerp → накопления нет, при завершении
    // речи добавки → 0 и поза возвращается к чистому idle.
    // + state.listenSpinePitch — наклон корпуса вперёд при слушании юзера (0 иначе).
    this.slerpHumanoidBoneRotation(
      'spine',
      state.breathCycle * 0.008 + state.speechSpinePitch + state.listenSpinePitch,
      -sway * cfg.spineYawAmplitude + state.speechSpineYaw,
      -sway * cfg.spineRollAmplitude + swaySecondary * 0.008 + state.speechSpineRoll,
      0.05,
    );

    // Ноги фиксируем ПОСЛЕ записи таза этого кадра (используем итоговый поворот hips).
    this.stabilizeLegs();
  }

  // Фиксация ног: компенсирует поворот таза на бёдрах, чтобы ноги оставались
  // вертикальными в мире и не «качались маятником» вслед за idle-покачиванием
  // (верх корпуса при этом качается как раньше — он наследует поворот hips).
  //
  // Математика: мир-ориентация бедра = W_hipsParent · L_hips · L_leg. Хотим, чтобы
  // она равнялась rest-ориентации → L_leg_new = L_hips_new⁻¹ · L_hips_rest · L_leg_rest.
  // Первые два множителя — общая компенсация _hipsLegComp (одна на оба бедра).
  // Бёдра — единственный писатель этих костей; голени/стопы (их дети) при rest-локали
  // автоматически встают в rest-ориентацию. Трансляцию таза (±~1 см вбок) не трогаем:
  // её вклад в положение стоп мал, а компенсация позиции дала бы сдвиг меша в тазу.
  private stabilizeLegs(): void {
    if (!this.config.idle.lockLegs) return;
    const hips = this.getHumanoidBoneNode('hips');
    const hipsRest = this.refs.humanoidRestPose['hips'];
    if (!hips || !hipsRest) return;

    // _hipsLegComp = L_hips_new⁻¹ · L_hips_rest
    _hipsLegComp.copy(hips.quaternion).invert().multiply(hipsRest.quaternion);

    for (const legName of LEG_LOCK_BONES) {
      const leg = this.getHumanoidBoneNode(legName);
      const legRest = this.refs.humanoidRestPose[legName];
      if (!leg || !legRest) continue;
      // L_leg_new = _hipsLegComp · L_leg_rest
      leg.quaternion.copy(_hipsLegComp).multiply(legRest.quaternion);
    }
  }

  // --- Кисти: расслабленные пальцы ---
  // Единственный писатель запястий и пальцев: slerp к цели, предрассчитанной при загрузке
  // (buildHandPoseTargets), той же мягкостью, что руки в updateIdlePose. Поза статична,
  // но перезаписывается каждый кадр — так клип-слой честно считает пальцы live
  // (снапшот «живой» позы = наша цель), и возврат после VRMA-клипа идёт к расслабленной
  // кисти, а не к прямому rest. Без целей (слой выключен / нет костей) — no-op.
  private updateHandPose(): void {
    const targets = this.refs.handPoseTargets;
    if (targets.length === 0) return;
    const alpha = this.perFrame(this.config.idle.poseLerpSpeed);
    for (const { node, target } of targets) node.quaternion.slerp(target, alpha);
  }

  // --- Речевой слой «оживления» ---
  // Дополняет анимацию рта во время речи: кивки/повороты головы, лёгкое покачивание
  // корпуса и мягкая мимика. Вызывается ПОСЛЕ updateIdlePose/updateBreathing, чтобы
  // аддитивно лечь поверх их позы. Спокойный режим (нет речи) не затрагивается:
  // огибающая speechEnv затухает к нулю, и слой перестаёт трогать позу.
  private clearSpeechBodyTerms(): void {
    this.state.speechSpinePitch = 0;
    this.state.speechSpineYaw = 0;
    this.state.speechSpineRoll = 0;
    this.state.speechChestPitch = 0;
    this.state.speechHipsX = 0;
  }

  private clearSpeechHead(): void {
    this.state.speechHeadX = 0;
    this.state.speechHeadY = 0;
    this.state.speechHeadZ = 0;
  }

  private updateSpeechMotion(dt: number): void {
    const cfg = this.config.speech;
    const state = this.state;
    if (!cfg.enabled || !this.refs.vrm?.humanoid) {
      this.clearSpeechBodyTerms();
      this.clearSpeechHead();
      return;
    }

    state.speechTime += dt;

    // Огибающая: 1 пока говорим, 0 в тишине; разные скорости на нарастание/затухание.
    const target = this.audio.isSpeaking() ? 1 : 0;
    const ease = target > state.speechEnv ? cfg.attack : cfg.release;
    state.speechEnv = THREE.MathUtils.lerp(state.speechEnv, target, this.perFrame(ease));

    const env = state.speechEnv;
    // Полностью затухло — обнуляем добавки и выходим. Корпус идёт чисто по idle,
    // голова/шея уже в rest (последняя дельта была ничтожна).
    if (env < 0.002) {
      this.clearSpeechBodyTerms();
      this.clearSpeechHead();
      state.nodImpulse = 0;
      state.browWeight = 0;
      state.speechQuietTime = 0;
      state.accentArmed = true; // новая реплика начинает с готовым акцент-кивком
      state.speechEnergy = 0;
      // Сброс джиттер-дрейфа: визуально незаметен (выход умножен на env ≈ 0),
      // зато следующая реплика стартует из центра и сразу берёт свежую цель.
      state.headJitterTargetX = 0;
      state.headJitterTargetY = 0;
      state.headJitterTargetZ = 0;
      state.headJitterX = 0;
      state.headJitterY = 0;
      state.headJitterZ = 0;
      state.headJitterVelX = 0;
      state.headJitterVelY = 0;
      state.headJitterVelZ = 0;
      state.headJitterNextSec = 0;
      return;
    }

    const t = state.speechTime;
    const emphasis = state.audioLevel; // 0..jawMax, уже сглажен в updateJaw (быстро, послогово)

    // Медленная огибающая энергии — для амплитуд головы/мимики (см. конфиг):
    // липсинковый emphasis дрожит послогово и как множитель амплитуды дёргал бы
    // голову; энергия же надувается/сдувается за секунды.
    const energyEase = emphasis > state.speechEnergy ? cfg.energyAttack : cfg.energyRelease;
    state.speechEnergy = THREE.MathUtils.lerp(
      state.speechEnergy,
      emphasis,
      this.perFrame(energyEase),
    );

    // ── КИВОК-АКЦЕНТ НА ГРАНИЦАХ ФРАЗ (по огибающей) ────────────
    // Детект «начала фразы»: громкость поднялась выше порога после паузы ≥ gapSec.
    const sn = cfg.sentenceNod;
    if (sn.enabled) {
      if (state.audioLevel < sn.onsetLevel) {
        state.speechQuietTime += dt;
      } else {
        if (state.speechQuietTime > sn.gapSec) state.nodImpulse = sn.amp;
        state.speechQuietTime = 0;
      }
      state.nodImpulse = THREE.MathUtils.lerp(state.nodImpulse, 0, this.perFrame(sn.decay));
    } else {
      state.nodImpulse = 0;
    }

    // ── ГОЛОВА/ШЕЯ → пишем дельты в state; применит updateHead (суммирует с
    // listenHead*, чтобы речевой и «слушающий» слои не перезаписывали кость). ─
    const h = cfg.head;
    if (h.enabled) {
      const j = h.jitter;
      // Джиттер-дрейф (VMagicMirror-паттерн): по таймеру — новая случайная цель;
      // диапазон целей дышит МЕДЛЕННОЙ энергией речи (не послоговой громкостью —
      // та дёргала голову).
      if (t >= state.headJitterNextSec) {
        const range = 1 + state.speechEnergy * h.energyGain;
        state.headJitterTargetX = (Math.random() * 2 - 1) * j.pitchRange * range;
        state.headJitterTargetY = (Math.random() * 2 - 1) * j.yawRange * range;
        state.headJitterTargetZ = (Math.random() * 2 - 1) * j.tiltRange * range;
        state.headJitterNextSec =
          t + j.retargetMinSec + Math.random() * (j.retargetMaxSec - j.retargetMinSec);
      }

      // К цели — демпфированная пружина (изинг «разгон-торможение»). Шаг
      // клампится: rAF после паузы может принести дельту в секунды.
      const sdt = Math.min(dt, 0.05);
      [state.headJitterX, state.headJitterVelX] = springStep(
        state.headJitterX,
        state.headJitterVelX,
        state.headJitterTargetX,
        j.stiffness,
        j.dampingRatio,
        sdt,
      );
      [state.headJitterY, state.headJitterVelY] = springStep(
        state.headJitterY,
        state.headJitterVelY,
        state.headJitterTargetY,
        j.stiffness,
        j.dampingRatio,
        sdt,
      );
      [state.headJitterZ, state.headJitterVelZ] = springStep(
        state.headJitterZ,
        state.headJitterVelZ,
        state.headJitterTargetZ,
        j.stiffness,
        j.dampingRatio,
        sdt,
      );

      // Акцент-кивок: гладкий бамп sin²(π·t̂) (нулевая скорость на краях — без
      // «тика»). Триггер по фронту громкости с гистерезисом (rearmBelow) и
      // рефрактерным периодом (minIntervalSec); направление «вниз» — leanSign.
      const a = h.accent;
      let accentNod = 0;
      if (a.enabled) {
        if (state.accentArmed && emphasis >= a.threshold && t >= state.accentNextAllowedSec) {
          state.accentStartSec = t;
          // Пауза до следующего кивка рандомизируется — фиксированная читается
          // как метроном на связной речи (порог там пересекается постоянно).
          state.accentNextAllowedSec = t + a.minIntervalSec + Math.random() * a.intervalJitterSec;
          state.accentArmed = false;
        }
        if (!state.accentArmed && emphasis < a.rearmBelow) state.accentArmed = true;
        const at = (t - state.accentStartSec) / a.durationSec;
        if (at >= 0 && at < 1) {
          const s = Math.sin(Math.PI * at);
          accentNod = this.refs.leanSign * a.amp * s * s;
        }
      }

      state.speechHeadX = env * (state.headJitterX + accentNod) + state.nodImpulse;
      state.speechHeadY = env * state.headJitterY;
      state.speechHeadZ = env * state.headJitterZ;
    } else {
      this.clearSpeechHead();
    }

    // ── КОРПУС (только пишем добавки в state; применят их idle/breathing) ─
    const b = cfg.body;
    if (b.enabled) {
      const sway = Math.sin(t * PI2 * b.swayFreq);
      const sway2 = Math.sin(t * PI2 * b.swayFreq * 0.6 + 1.0);
      const shift = Math.sin(t * PI2 * b.shiftFreq + 0.5); // фаза вне синхрона со sway
      state.speechSpinePitch = sway2 * b.pitchAmp * env;
      state.speechSpineYaw = sway * b.yawAmp * env;
      state.speechSpineRoll = sway * b.rollAmp * env;
      state.speechChestPitch = emphasis * b.chestPitch * env;
      state.speechHipsX = shift * b.shiftAmp * env; // лёгкий боковой перенос веса
    } else {
      this.clearSpeechBodyTerms();
    }

    // ── МИМИКА ──────────────────────────────────────────────────
    const f = cfg.face;
    if (f.enabled) {
      const name = f.expressions.find((n) => this.hasVRMExpression(n));
      if (name) {
        // Два несоизмеримых синуса вместо одного — ритм не читается как метроном;
        // плюс вклад МЕДЛЕННОЙ энергии речи (levelBoost): на энергичной фразе
        // улыбка ярче (послоговая громкость мерцала бы весом выражения).
        const pulse =
          0.5 + 0.3 * Math.sin(t * PI2 * f.freq) + 0.2 * Math.sin(t * PI2 * f.freq * 1.73 + 0.9);
        const weight = env * f.amount * Math.min(1, pulse + state.speechEnergy * f.levelBoost);
        // max — чтобы не стирать микровыражения, если канал совпал.
        this.setVRMExpression(name, Math.max(this.getVRMExpression(name), weight));
      }

      // Бровь/удивление на акцентах (громких слогах), сглаженно.
      const br = f.brow;
      if (br?.enabled && this.hasVRMExpression(br.expression)) {
        const browTarget = Math.min(Math.max(0, emphasis - br.threshold) * br.gain, br.max) * env;
        state.browWeight = THREE.MathUtils.lerp(
          state.browWeight,
          browTarget,
          this.perFrame(br.smooth),
        );
        this.setVRMExpression(
          br.expression,
          Math.max(this.getVRMExpression(br.expression), state.browWeight),
        );
      }
    }
  }

  // --- Микрореакция «слушаю» (на речь ПОЛЬЗОВАТЕЛЯ) ---
  // Когда говорит пользователь (голос — VAD/PTT, или фокус в чате), модель
  // «навостряет уши»: лёгкий наклон корпуса вперёд + наклон/доворот головы,
  // фиксация взгляда, бровь и моргание на старте, лёгкое замирание тела. Пишет
  // добавки в state (применяют их штатные писатели: spine — updateIdlePose, голова
  // — updateHead, взгляд — updateEyeSaccades), импульс брови ставит сам. Пока
  // говорит САМА модель (TTS) — реакция подавляется (приоритет у речи модели).
  private clearListenTerms(): void {
    this.state.listenEnv = 0;
    this.state.listenSpinePitch = 0;
    this.state.listenHeadX = 0;
    this.state.listenHeadY = 0;
    this.state.listenHeadZ = 0;
    this.state.listenBrowImpulse = 0;
  }

  private updateListeningReaction(): void {
    const cfg = this.config.listen;
    const state = this.state;
    if (!cfg.enabled || !this.refs.vrm?.humanoid) {
      this.clearListenTerms();
      state.wasListening = false;
      return;
    }

    // Приоритет речи модели: пока говорит сама — «слушания» нет.
    const attention: UserAttention = this.audio.isSpeaking()
      ? 'none'
      : this.audio.getUserAttention();
    const voiceNow = attention === 'voice';

    // Фронт голосового «слушания» → бровь + моргание на старте (только голос, не чат).
    if (voiceNow && !state.wasListening) {
      if (cfg.brow?.enabled) state.listenBrowImpulse = cfg.brow.amp;
      if (cfg.blinkOnStart) state.listenBlinkPending = true;
    }
    state.wasListening = voiceNow;

    // Огибающая к целевой интенсивности (голос = 1, чат = chatLevel, иначе 0).
    const target = voiceNow ? 1 : attention === 'chat' ? cfg.chatLevel : 0;
    const ease = target > state.listenEnv ? cfg.attack : cfg.release;
    state.listenEnv = THREE.MathUtils.lerp(state.listenEnv, target, this.perFrame(ease));
    const env = state.listenEnv;

    // Наклон корпуса вперёд (через idle spine slerp; знак авто-калиброван).
    state.listenSpinePitch = this.refs.leanSign * cfg.leanAmp * env;

    // Голова: наклон вбок/доворот «прислушивания» + опционально лёгкий наклон вниз.
    // Пишем дельты — суммирует updateHead вместе с речевыми.
    state.listenHeadX = this.refs.leanSign * cfg.headPitch * env;
    state.listenHeadY = cfg.headYaw * env;
    state.listenHeadZ = cfg.headTilt * env;

    // Бровь на старте — затухающий импульс.
    state.listenBrowImpulse = THREE.MathUtils.lerp(
      state.listenBrowImpulse,
      0,
      this.perFrame(cfg.browDecay),
    );
    const br = cfg.brow;
    if (br?.enabled && this.hasVRMExpression(br.expression)) {
      this.setVRMExpression(
        br.expression,
        Math.max(this.getVRMExpression(br.expression), state.listenBrowImpulse),
      );
    }
  }

  // Дрейф головы в покое.
  // Голова слегка живёт и в тишине — профиль «тихий» VMagicMirror: редкие
  // ленивые переориентации малого диапазона (случайная цель → демпфированная
  // пружина, механика та же, что у речевого дрейфа). Пишет дельты в
  // state.idleDrift*, применяет их updateHead. Вес вклада (idleDriftWeight)
  // гаснет в речи (там работает речевой дрейф) и при слушании — той же ручкой
  // listen.stillness, что глушит idle-покачивание корпуса (внимание = замирание).
  // Пружина при этом продолжает дрейфовать «невидимо» — возврат веса плавный.
  // Сброс «тихого» дрейфа в нейтраль + отложенный первый ретаргет. Зовётся при
  // (пере)загрузке модели: без этого первая случайная цель бралась на первом же
  // кадре и аватар появлялся с уже наклонённой головой. При загрузке
  // модель стоит ровно первый интервал
  // retargetMin..MaxSec и только потом начинает жить.
  private resetHeadIdleDrift(): void {
    const cfg = this.config.idle.headDrift;
    const state = this.state;
    state.idleDriftTime = 0;
    state.idleDriftTargetX = 0;
    state.idleDriftTargetY = 0;
    state.idleDriftTargetZ = 0;
    state.idleDriftX = 0;
    state.idleDriftY = 0;
    state.idleDriftZ = 0;
    state.idleDriftVelX = 0;
    state.idleDriftVelY = 0;
    state.idleDriftVelZ = 0;
    state.idleDriftNextSec =
      cfg.retargetMinSec + Math.random() * (cfg.retargetMaxSec - cfg.retargetMinSec);
  }

  private updateHeadIdleDrift(dt: number): void {
    const cfg = this.config.idle.headDrift;
    const state = this.state;
    if (!cfg.enabled || !this.refs.vrm?.humanoid) {
      state.idleDriftWeight = 0;
      return;
    }

    state.idleDriftTime += dt;
    if (state.idleDriftTime >= state.idleDriftNextSec) {
      state.idleDriftTargetX = (Math.random() * 2 - 1) * cfg.pitchRange;
      state.idleDriftTargetY = (Math.random() * 2 - 1) * cfg.yawRange;
      state.idleDriftTargetZ = (Math.random() * 2 - 1) * cfg.tiltRange;
      state.idleDriftNextSec =
        state.idleDriftTime +
        cfg.retargetMinSec +
        Math.random() * (cfg.retargetMaxSec - cfg.retargetMinSec);
    }

    const sdt = Math.min(dt, 0.05);
    [state.idleDriftX, state.idleDriftVelX] = springStep(
      state.idleDriftX,
      state.idleDriftVelX,
      state.idleDriftTargetX,
      cfg.stiffness,
      cfg.dampingRatio,
      sdt,
    );
    [state.idleDriftY, state.idleDriftVelY] = springStep(
      state.idleDriftY,
      state.idleDriftVelY,
      state.idleDriftTargetY,
      cfg.stiffness,
      cfg.dampingRatio,
      sdt,
    );
    [state.idleDriftZ, state.idleDriftVelZ] = springStep(
      state.idleDriftZ,
      state.idleDriftVelZ,
      state.idleDriftTargetZ,
      cfg.stiffness,
      cfg.dampingRatio,
      sdt,
    );

    const listenCfg = this.config.listen;
    state.idleDriftWeight = (1 - state.speechEnv) * (1 - state.listenEnv * listenCfg.stillness);
  }

  // Единый писатель головы: суммирует дельты речевого, «слушающего» и
  // idle-дрейф слоёв и применяет их ОДИН раз (от rest). Так слои не
  // перезаписывают кость друг друга; при нулевых дельтах голова/шея точно в rest.
  private updateHead(): void {
    if (!this.refs.vrm?.humanoid) return;
    const nf = this.config.speech.head.neckFactor;
    const s = this.state;
    const dw = s.idleDriftWeight;
    const hx = s.speechHeadX + s.listenHeadX + s.idleDriftX * dw;
    const hy = s.speechHeadY + s.listenHeadY + s.idleDriftY * dw;
    const hz = s.speechHeadZ + s.listenHeadZ + s.idleDriftZ * dw;
    // Статическая опора idle.headBase (наклон к камере) прибавляется к сумме
    // дельт здесь же — писатель по-прежнему один. Шея получает СВОЮ долю базы,
    // а не pitch × neckFactor: neckFactor масштабирует динамику, не опору.
    const base = this.config.idle.headBase;
    const baseHead = this.refs.leanSign * base.pitch;
    const baseNeck = this.refs.leanSign * base.neckPitch;
    this.setBoneRotationFromRest('head', hx + baseHead, hy, hz);
    this.setBoneRotationFromRest('neck', hx * nf + baseNeck, hy * nf, hz * nf);
  }

  // --- Саккады глаз ---
  // Редкие мелкие подёргивания взгляда (как у живых глаз / витуберов). Работает
  // всегда: кости leftEye/rightEye больше никто не пишет, ставим их от rest. Если
  // у модели нет глазных костей (взгляд через выражения) — setBoneRotationFromRest
  // просто ничего не делает.
  private updateEyeSaccades(now: number): void {
    const cfg = this.config.eyes;
    const state = this.state;
    if (!cfg.enabled || !this.refs.vrm?.humanoid) return;

    // Полная фиксация взгляда по центру: слушание юзера (config.listen.lockGaze)
    // и VRMA-клип (головой/глазами управляет клип, случайная саккада поверх
    // читалась бы как дёргание; если у клипа свои eye-треки — бленд их применит).
    // При речи уменьшаем амплитуду саккад и чаще возвращаем взгляд в центр.
    // При speakingSaccadeScale = 0 взгляд фиксируется.
    const listenCfg = this.config.listen;
    const speakingHold = cfg.holdCenterWhileSpeaking && this.audio.isSpeaking();
    const holdCenter =
      (speakingHold && cfg.speakingSaccadeScale <= 0) ||
      (listenCfg.enabled && listenCfg.lockGaze && state.listenEnv > 0.05) ||
      (this.clipAction !== null && this.clipWeight > 0.05);

    if (holdCenter) {
      // Держим взгляд по центру и не накапливаем новые саккады, чтобы модель
      // смотрела на собеседника, а не отводила глаза.
      state.eyeTargetX = 0;
      state.eyeTargetY = 0;
      state.nextSaccade = now + cfg.minInterval;
    } else if (now >= state.nextSaccade) {
      const scale = speakingHold ? cfg.speakingSaccadeScale : 1;
      const centerBias = speakingHold
        ? Math.max(cfg.centerBias, cfg.speakingCenterBias)
        : cfg.centerBias;
      // Часть саккад возвращает взгляд в центр, чтобы он не «уплывал» в сторону.
      if (Math.random() < centerBias) {
        state.eyeTargetX = 0;
        state.eyeTargetY = 0;
      } else {
        state.eyeTargetX = (Math.random() * 2 - 1) * cfg.rangeX * scale;
        state.eyeTargetY = (Math.random() * 2 - 1) * cfg.rangeY * scale;
      }
      state.nextSaccade =
        now + cfg.minInterval + Math.random() * (cfg.maxInterval - cfg.minInterval);
    }

    // Быстрый «скачок» к цели и удержание — характерная резкость саккады.
    const snap = this.perFrame(cfg.snap);
    state.eyeCurX = THREE.MathUtils.lerp(state.eyeCurX, state.eyeTargetX, snap);
    state.eyeCurY = THREE.MathUtils.lerp(state.eyeCurY, state.eyeTargetY, snap);

    this.setBoneRotationFromRest('leftEye', state.eyeCurX, state.eyeCurY, 0);
    this.setBoneRotationFromRest('rightEye', state.eyeCurX, state.eyeCurY, 0);
  }

  // ============================================
  // VRMA CLIP LAYER — готовые keyframe-анимации поверх процедурного слоя
  // ============================================
  // Процедурные писатели продолжают работать независимо от клипов
  // и не знают о клипах. Каждый кадр после них: снапшот «живой» позы P затронутых
  // костей → clipMixer.update пишет позу клипа C в те же (нормализованные) кости
  // → per-bone slerp(P, C, clipWeight) → vrm.update. Огибающая clipWeight даёт
  // плавный вход из живого покачивания и выход обратно; после выхода процедурные
  // slerp-писатели сами мягко доводят позу до idle. Ручной бленд вместо
  // AnimationMixer.crossFade потому, что микшер при весе < 1 блендит с
  // «замороженной» позой (originalState первого биндинга), а не с живой.

  /** Только изменения доступности. Хвост речи и конец явного клипа видны именно здесь. */
  observeIdleAvailability(listener?: (blocked: boolean, lookAt: boolean) => void): void {
    this.idleAvailability = listener;
    this.idleBlocked = undefined;
    this.reportIdleAvailability();
  }

  private blocksIdle(): boolean {
    return (
      this.disposed ||
      !this.state.loaded ||
      !this.refs.vrm ||
      this.paused ||
      this.editMode ||
      this.interaction?.active ||
      this.explicitLoads > 0 ||
      this.getActiveClipName() !== null ||
      this.audio.isSpeaking() ||
      this.audio.getUserAttention() !== 'none' ||
      this.state.speechEnv >= 0.002 ||
      this.state.listenEnv >= 0.002
    );
  }

  private reportIdleAvailability(): void {
    if (!this.idleAvailability) return;
    if (!this.getAnimationSettings?.()?.idleAnimationsEnabled) {
      this.idleBlocked = undefined;
      return;
    }
    const blocked = this.blocksIdle();
    if (blocked === this.idleBlocked) return;
    this.idleBlocked = blocked;
    this.idleAvailability(blocked, !!this.lookAtProxy);
  }

  async playIdleAnimation(
    bytes: ArrayBuffer,
    opts: {
      token: string;
      id: string;
      version: string;
      confirm: () => Promise<boolean>;
      current: () => boolean;
      onEnd: () => void;
    },
  ): Promise<boolean> {
    const model = this.loadToken;
    const allowed = (): boolean =>
      model === this.loadToken &&
      opts.current() &&
      !this.clipAction &&
      !this.blocksIdle() &&
      this.getAnimationSettings?.()?.idleAnimationsEnabled === true;
    if (!allowed()) return false;
    const animation = await this.parseVrma(bytes, opts.id, opts.version);
    if (!allowed() || !(await opts.confirm()) || !allowed()) return false;
    this.startClip(animation, opts.id, undefined, opts.onEnd, opts.token);
    return true;
  }

  /** Адресная отмена не затрагивает ожидающую явную команду и её музыку. */
  stopIdleAnimation(token?: string): void {
    if (!this.idleToken || (token && token !== this.idleToken)) return;
    if (this.paused) {
      // На паузе нет кадров для фейда. При возврате не показываем старый жест.
      this.restoreClipBase();
      this.cleanupClip();
      return;
    }
    this.clipPhase = 'out';
    this.clipFadeOutSec = this.config.clip.retriggerFadeOutSec;
  }

  /**
   * Проиграть VRMA-анимацию (байты .vrma). Промис резолвится ПОСЛЕ СТАРТА клипа
   * (не после окончания — клип может длиться десятки секунд). Активный клип
   * вытесняется ускоренным фейд-аутом, новый стартует после него. `name` — ключ
   * кэша распарсенных анимаций (повторный вызов не парсит заново). `onEnd` —
   * колбэк конца жизни клипа (затухание/стоп/вытеснение/смена модели — ровно один
   * раз в любом исходе); хост вешает на него сопровождение (музыку). `repeat` —
   * повтор клипа: число кругов встык или 'loop' (без конца — до stopAnimation,
   * вытеснения или смены модели); нет ⇒ один проход.
   */
  async playAnimation(
    bytes: ArrayBuffer,
    opts: { name: string; repeat?: number | 'loop'; onEnd?: () => void },
  ): Promise<void> {
    if (this.disposed) throw new Error('Avatar engine is disposed');
    if (!this.state.loaded || !this.refs.vrm) throw new Error('Avatar model is not loaded yet');

    this.explicitLoads++;
    this.stopIdleAnimation();
    this.reportIdleAvailability();
    const model = this.loadToken;
    let animation: VRMAnimation;
    try {
      animation = await this.parseVrma(bytes, opts.name);
    } finally {
      this.explicitLoads--;
    }
    // Пока парсили, движок могли задиспозить или увести модель.
    if (this.disposed || model !== this.loadToken || !this.state.loaded || !this.refs.vrm) {
      throw new Error('Avatar model is not available');
    }

    if (this.clipAction) {
      // Вытеснение: текущий клип ускоренно затухает (retriggerFadeOutSec),
      // pendingClip стартует из cleanupClip, когда вес дойдёт до нуля. Сброс
      // clipFadeOutSec — уже идущий (в т.ч. ранний) фейд мог быть длинным.
      // Если слот pendingClip уже был занят — тот клип вытесняется, не сыграв
      // ни кадра, и это конец его жизни: onEnd обязан вызваться (контракт
      // «ровно один раз в любом исходе», иначе сопровождение-музыка осиротеет;
      // по образцу teardownClipLayer).
      const displacedOnEnd = this.pendingClip?.onEnd;
      this.pendingClip = { animation, name: opts.name, repeat: opts.repeat, onEnd: opts.onEnd };
      this.clipFadeOutSec = null;
      this.clipPhase = 'out';
      try {
        displacedOnEnd?.();
      } catch (err) {
        console.error('[AvatarEngine] Clip onEnd callback threw:', err);
      }
      return;
    }
    this.startClip(animation, opts.name, opts.repeat, opts.onEnd);
  }

  /** Остановить активный клип (плавный фейд-аут к процедурной позе). No-op без клипа. */
  stopAnimation(): void {
    if (!this.clipAction || this.getActiveClipName() === null) return;
    const onEnd = this.pendingClip?.onEnd;
    this.pendingClip = null;
    try {
      onEnd?.();
    } catch (err) {
      console.error('[AvatarEngine] Clip onEnd callback threw:', err);
    }
    // Если фейд уже идёт (ранний/finished) — не перезапускаем его; иначе стартуем
    // с пересчётом длительности по текущей позе.
    if (this.clipPhase !== 'out') {
      this.clipFadeOutSec = null;
      this.clipPhase = 'out';
    }
  }

  /** Для явных команд. Во время выхода из idle уже можно остановить ожидающий клип. */
  getActiveClipName(): string | null {
    return this.idleToken ? (this.pendingClip?.name ?? null) : this.clipName;
  }

  // Парсинг .vrma с кэшем. VRMAnimation не привязана к модели — кэш переживает
  // смену аватара (клип пересоздаётся per-модель в startClip). Размер ограничен
  // VRMA_CACHE_MAX записями с LRU-вытеснением: порядок итерации Map — порядок
  // вставки, попадание переставляет запись в «свежий» конец.
  private async parseVrma(
    bytes: ArrayBuffer,
    name: string,
    version?: string,
  ): Promise<VRMAnimation> {
    const key = version ? `idle:${name}:${version}` : `explicit:${name}:${bytes.byteLength}`;
    const cached = this.vrmaCache.get(key);
    if (cached) {
      this.vrmaCache.delete(key);
      this.vrmaCache.set(key, cached);
      return cached;
    }

    const gltf = await new Promise<GLTF>((resolve, reject) => {
      this.gltfLoader.parse(bytes, '', resolve, reject);
    });
    const animations = (gltf.userData as { vrmAnimations?: VRMAnimation[] }).vrmAnimations;
    if (!animations || animations.length === 0) {
      throw new Error('No VRM animation found in the file');
    }
    if (version) {
      for (const old of this.vrmaCache.keys()) {
        if (old.startsWith(`idle:${name}:`)) this.vrmaCache.delete(old);
      }
    }
    // Вытеснение самой давней записи (первая в порядке итерации).
    while (this.vrmaCache.size >= VRMA_CACHE_MAX) {
      const oldest = this.vrmaCache.keys().next().value;
      if (oldest === undefined) break;
      this.vrmaCache.delete(oldest);
    }
    this.vrmaCache.set(key, animations[0]);
    return animations[0];
  }

  private startClip(
    animation: VRMAnimation,
    name: string,
    repeat: number | 'loop' | undefined,
    onEnd?: () => void,
    idleToken?: string,
  ): void {
    const vrm = this.refs.vrm;
    if (!vrm) {
      onEnd?.();
      return;
    }

    if (!this.clipMixer) {
      // Нормализованный риг three-vrm лежит прямо в vrm.scene — микшер на нём
      // находит и кости, и expression/lookAt-треки.
      this.clipMixer = new THREE.AnimationMixer(vrm.scene);
      this.clipMixer.addEventListener('finished', this.handleClipFinished);
    }

    const clip = createVRMAnimationClip(animation, vrm);
    if (idleToken) {
      // Моргание, рот и мимика остаются у System 1. Не даём повреждённым
      // данным попасть в кости (включая деление на ноль при переносе таза).
      const eyes =
        animation.lookAtTrack && vrm.lookAt
          ? [this.getHumanoidBoneNode('leftEye')?.name, this.getHumanoidBoneNode('rightEye')?.name]
          : [];
      clip.tracks = clip.tracks.filter(
        (track) =>
          !track.name.endsWith('.weight') &&
          !eyes.some((eye) => eye && track.name === eye + '.quaternion'),
      );
      if (
        !clip.tracks.length ||
        !Number.isFinite(clip.duration) ||
        clip.duration <= 0 ||
        clip.tracks.some(
          (track) =>
            !track.values.every(Number.isFinite) ||
            !track.times.every(
              (time, i, times) => Number.isFinite(time) && time >= 0 && (!i || time > times[i - 1]),
            ),
        )
      ) {
        throw new Error('Invalid idle tracks');
      }
    }
    // В пре-клип буфере нельзя оставлять вклад жеста, особенно у голеней
    // и второй грудной кости без собственного процедурного писателя.
    if (!idleToken) this.interaction?.release();
    this.interaction?.restore();
    this.body?.restore();
    this.collectClipTargets(clip, !!idleToken);

    const action = this.clipMixer.clipAction(clip);
    // Повтор: N кругов встык (LoopRepeat — стык без сглаживания, у клипа
    // последний кадр должен совпадать с первым) или 'loop' — без конца; иначе один проход.
    const loops = repeat === 'loop' ? Infinity : Math.max(1, Math.floor(repeat ?? 1));
    if (loops > 1) action.setLoop(THREE.LoopRepeat, loops);
    else action.setLoop(THREE.LoopOnce, 1);
    // Держать последний кадр, пока идёт наш фейд-аут (иначе после 'finished'
    // микшер бросил бы кости в первый кадр/bind-позу).
    action.clampWhenFinished = true;
    action.play();

    this.clipName = name;
    this.idleToken = idleToken ?? null;
    this.clipWeight = 0;
    this.clipPhase = 'in';
    this.clipFadeOutSec = null;
    this.clipLoops = loops;
    this.clipElapsed = 0;
    this.clipOnEnd = onEnd ?? null;
    this.clipAction = action;
    const loopsLabel = loops === Infinity ? ', loop' : loops > 1 ? ` ×${loops}` : '';
    console.log(
      `[AvatarEngine] VRMA clip started: ${name} (${clip.duration.toFixed(1)}s${loopsLabel})`,
    );
  }

  // Собрать таргеты бленда из треков клипа. live = у кости есть процедурный
  // писатель (тогда buf обновляется каждый кадр «живой» позой); остальным buf
  // остаётся пре-клип позой — точка возврата фейд-аута.
  private collectClipTargets(clip: THREE.AnimationClip, idle: boolean): void {
    const vrm = this.refs.vrm;
    this.clipRotTargets = [];
    this.clipPosTargets = [];
    this.clipWeightTargets = [];
    if (!vrm) return;

    // live-кости — СТРОГО те, у которых есть процедурный писатель, перезаписывающий
    // кость каждый кадр. Пометить live кость без писателя нельзя: её буфер снимался
    // бы с её же не обновляемого значения, и после фейд-аута кость навсегда застряла
    // бы в позе клипа. Классический пример — вторая грудная кость: дыхание пишет
    // только ВЕРХНЮЮ из имеющихся (upperChest ?? chest), другая — без писателя.
    const liveNames = new Set<string>([
      'head',
      'neck', // updateHead
      'hips',
      'spine', // updateIdlePose (rot+pos / slerp)
      'leftShoulder',
      'rightShoulder',
      'leftUpperArm',
      'rightUpperArm',
      'leftLowerArm',
      'rightLowerArm', // updateIdlePose
    ]);
    // Дыхание пишет ровно одну грудную кость (приоритет upperChest).
    if (this.refs.humanoidRestPose.upperChest) liveNames.add('upperChest');
    else if (this.refs.humanoidRestPose.chest) liveNames.add('chest');
    // Саккады пишут глаза только когда включены.
    if (this.config.eyes.enabled) {
      liveNames.add('leftEye');
      liveNames.add('rightEye');
    }
    // Бёдра пишутся процедурно только при lockLegs (stabilizeLegs).
    if (this.config.idle.lockLegs) {
      for (const legName of LEG_LOCK_BONES) liveNames.add(legName);
    }

    const liveNodes = new Set<THREE.Object3D>();
    if (this.mouth?.jaw) liveNodes.add(this.mouth.jaw);
    for (const boneName of liveNames) {
      const node = this.getHumanoidBoneNode(boneName);
      if (node) liveNodes.add(node);
    }
    // Кисти (запястья + пальцы) пишет updateHandPose — live ровно те кости,
    // которым слой кистей дал цели; при выключенном слое писателя нет, и они, как
    // раньше, возвращаются к пре-клип позе.
    for (const { node } of this.refs.handPoseTargets) liveNodes.add(node);

    for (const track of clip.tracks) {
      const { nodeName, propertyName } = THREE.PropertyBinding.parseTrackName(track.name);
      if (!nodeName) continue;
      const node = THREE.PropertyBinding.findNode(vrm.scene, nodeName) as
        | (THREE.Object3D & { weight?: number })
        | null
        | false;
      if (!node) continue;
      // У idle взгляд уходит с запястья по той же огибающей, что и голова.
      if (!idle && node === this.lookAtProxy) continue;

      const live = liveNodes.has(node) || !!this.body?.owns(node) || !!this.interaction?.owns(node);
      const sample = idle || this.body || this.interaction;
      if (propertyName === 'quaternion') {
        this.clipRotTargets.push({
          node,
          buf: node.quaternion.clone(),
          sample: sample || node === this.mouth?.jaw ? node.quaternion.clone() : undefined,
          live,
        });
      } else if (propertyName === 'position') {
        this.clipPosTargets.push({
          node,
          buf: node.position.clone(),
          sample: sample ? node.position.clone() : undefined,
          live,
        });
      } else if (propertyName === 'weight' && typeof node.weight === 'number') {
        this.clipWeightTargets.push(node as { weight: number });
      }
    }
  }

  private readonly handleClipFinished = (event: { action: THREE.AnimationAction }): void => {
    if (event.action === this.clipAction) this.clipPhase = 'out';
  };

  // Адаптивная длительность фейд-аута: чем дальше фактическая поза от покоя, тем
  // дольше возврат — большое перемещение за короткий фейд читается как рывок.
  // «Дальность» = максимум углового отклонения гуманоидных костей от rest-позы
  // (+ смещение таза как отдельный вклад: присед/прыжок).
  private computeFadeOutSec(): number {
    const cfg = this.config.clip;
    let far = 0; // 0 — поза покоя, 1+ — «далёкая» поза

    for (const boneName of HUMANOID_REST_BONES) {
      const node = this.getHumanoidBoneNode(boneName);
      const rest = this.refs.humanoidRestPose[boneName];
      if (!node || !rest) continue;
      far = Math.max(
        far,
        node.quaternion.angleTo(rest.quaternion) / Math.max(cfg.farPoseAngle, 0.01),
      );
    }

    const hips = this.getHumanoidBoneNode('hips');
    const hipsRest = this.refs.humanoidRestPose['hips'];
    if (hips && hipsRest) {
      const offset = tempVecA.copy(hips.position).sub(hipsRest.position).length();
      far = Math.max(far, offset / Math.max(cfg.farPoseOffset, 0.01));
    }

    const t = THREE.MathUtils.clamp(far, 0, 1);
    return THREE.MathUtils.lerp(cfg.fadeOutSec, cfg.farFadeOutSec, t);
  }

  // Сглаживатели System 1 должны продолжать собственное движение даже при
  // полном весе idle. Возвращаем позу до бленда за предыдущий кадр.
  private restoreClipBase(): void {
    for (const rt of this.clipRotTargets) rt.node.quaternion.copy(rt.buf);
    for (const pt of this.clipPosTargets) pt.node.position.copy(pt.buf);
  }

  // Покадровый шаг клип-слоя: вызывается ПОСЛЕ всех процедурных писателей и
  // ПЕРЕД vrm.update (см. animate). Без активного клипа — мгновенный no-op.
  private updateClipLayer(dt: number): void {
    const action = this.clipAction;
    const mixer = this.clipMixer;
    if (!action || !mixer) return;

    const cfg = this.config.clip;

    // Ранний фейд-аут: затухание стартует ЗА clipFadeOutSec ДО конца клипа и
    // доходит до нуля ровно к его финалу — движение растворяется в idle, пока
    // клип ещё ЖИВОЙ. Ждать 'finished' нельзя: clampWhenFinished замирает на
    // последнем кадре, и обрыв движения читается как рывок, какой бы плавной ни
    // была огибающая (листенер finished остаётся страховкой на случай паузы).
    if (this.clipPhase !== 'out') {
      const duration = action.getClip().duration;
      // Остаток — от общего времени всех кругов: action.time на каждом круге
      // LoopRepeat сбрасывается в 0. 'loop' (Infinity) — раннего фейда нет, клип живёт до
      // stopAnimation/вытеснения/смены модели. Один проход — то же, что прежнее action.time.
      const remaining = duration * this.clipLoops - this.clipElapsed;
      // Кап половиной клипа: короткий жест не должен «растворяться», едва начавшись.
      const planned = Math.min(this.computeFadeOutSec(), duration * 0.5);
      if (remaining <= planned) {
        this.clipPhase = 'out';
        this.clipFadeOutSec = Math.max(remaining, 0.01);
      }
    }

    if (this.clipPhase === 'in') {
      this.clipFadeOutSec = null; // вход обесценивает посчитанный ранее фейд-аут
      this.clipWeight += dt / Math.max(cfg.fadeInSec, 0.01);
      if (this.clipWeight >= 1) {
        this.clipWeight = 1;
        this.clipPhase = 'hold';
      }
    } else if (this.clipPhase === 'out') {
      // Длительность считается один раз на входе в фазу — по фактической позе.
      if (this.clipFadeOutSec === null) {
        this.clipFadeOutSec = this.pendingClip ? cfg.retriggerFadeOutSec : this.computeFadeOutSec();
      }
      this.clipWeight -= dt / Math.max(this.clipFadeOutSec, 0.01);
      if (this.clipWeight <= 0) {
        // Кости уже в «живой» позе этого кадра (писатели отработали) — просто
        // убираем клип; cleanup вернёт не-live кости к пре-клип позе.
        this.cleanupClip();
        return;
      }
    }

    // Снапшот «живой» процедурной позы P (не-live кости хранят пре-клип позу).
    // У idle и при наложении на жест возвращаем микшеру его последний отсчёт. На участках с постоянными
    // ключами он пропускает запись, в частности во время удержания взгляда.
    for (const rt of this.clipRotTargets) {
      if (rt.live) rt.buf.copy(rt.node.quaternion);
      if (rt.sample) rt.node.quaternion.copy(rt.sample);
    }
    for (const pt of this.clipPosTargets) {
      if (pt.live) pt.buf.copy(pt.node.position);
      if (pt.sample) pt.node.position.copy(pt.sample);
    }

    mixer.update(dt); // поза клипа C ложится в затронутые кости
    if (this.idleToken || this.body || this.interaction || this.mouth?.jaw) {
      for (const rt of this.clipRotTargets) rt.sample?.copy(rt.node.quaternion);
      for (const pt of this.clipPosTargets) pt.sample?.copy(pt.node.position);
    }
    this.clipElapsed += dt; // общее время клипа с учётом кругов (для раннего фейда)

    // Бленд P↔C по огибающей (при weight=1 клип пишет как есть). Вес проходит
    // через smoothstep: нулевые производные на краях фейда — линейный вес давал
    // «рывок» в момент старта и особенно финиша перехода.
    if (this.clipWeight < 1) {
      const w = this.clipWeight * this.clipWeight * (3 - 2 * this.clipWeight);
      for (const rt of this.clipRotTargets) {
        tempQuatA.copy(rt.node.quaternion);
        rt.node.quaternion.copy(rt.buf).slerp(tempQuatA, w);
      }
      for (const pt of this.clipPosTargets) {
        tempVecA.copy(pt.node.position);
        pt.node.position.copy(pt.buf).lerp(tempVecA, w);
      }
    }
  }

  // Штатное завершение клипа (вес дошёл до нуля): снять экшен, вернуть костям
  // правильные позы, обнулить веса expression-треков. Если ждёт pendingClip
  // (вытеснение) — стартовать его.
  private cleanupClip(): void {
    // ВАЖНО: three в action.stop()/uncacheClip восстанавливает всем анимированным
    // свойствам originalState — позу на момент СТАРТА клипа (_deactivateAction →
    // restoreOriginalState), т.е. телепортирует кости на один кадр. Поэтому:
    // (1) ДО stop фиксируем в буферах живую позу этого кадра (live-кости уже
    // записаны процедурными писателями; не-live хранят пре-клип позу),
    // (2) ПОСЛЕ stop возвращаем все таргеты из буферов.
    for (const rt of this.clipRotTargets) {
      if (rt.live) rt.buf.copy(rt.node.quaternion);
    }
    for (const pt of this.clipPosTargets) {
      if (pt.live) pt.buf.copy(pt.node.position);
    }

    const finishedName = this.clipName;
    if (this.clipAction && this.clipMixer) {
      const clip = this.clipAction.getClip();
      this.clipAction.stop();
      this.clipMixer.uncacheClip(clip);
    }

    for (const rt of this.clipRotTargets) rt.node.quaternion.copy(rt.buf);
    for (const pt of this.clipPosTargets) pt.node.position.copy(pt.buf);
    for (const wt of this.clipWeightTargets) wt.weight = 0;
    if (this.lookAtProxy) this.lookAtProxy.quaternion.identity();
    this.clipAction = null;
    this.clipName = null;
    this.idleToken = null;
    this.clipWeight = 0;
    this.clipFadeOutSec = null;
    this.clipLoops = 1;
    this.clipElapsed = 0;
    this.clipRotTargets = [];
    this.clipPosTargets = [];
    this.clipWeightTargets = [];

    // Конец жизни СТАРОГО клипа — до старта pending: сопровождение (музыка)
    // завершившегося клипа должно остановиться раньше, чем стартует новое.
    const onEnd = this.clipOnEnd;
    this.clipOnEnd = null;
    try {
      onEnd?.();
    } catch (err) {
      console.error('[AvatarEngine] Clip onEnd callback threw:', err);
    }

    const pending = this.pendingClip;
    this.pendingClip = null;
    if (pending && this.state.loaded) {
      this.startClip(pending.animation, pending.name, pending.repeat, pending.onEnd);
    } else {
      console.log(`[AvatarEngine] VRMA clip finished: ${finishedName}`);
    }
  }

  // Жёсткий сброс клип-слоя (смена модели/dispose): без фейдов и восстановлений —
  // модель уходит целиком. Кэш vrmaCache намеренно не трогаем.
  private teardownClipLayer(): void {
    // Конец жизни клипа и здесь: сопровождение (музыка) не должно пережить модель.
    // При вытеснении живы ДВА колбэка (активный клип + ожидающий) — вызываем оба.
    for (const onEnd of [this.clipOnEnd, this.pendingClip?.onEnd]) {
      try {
        onEnd?.();
      } catch (err) {
        console.error('[AvatarEngine] Clip onEnd callback threw:', err);
      }
    }
    this.clipOnEnd = null;
    if (this.clipMixer) {
      this.clipMixer.removeEventListener('finished', this.handleClipFinished);
      this.clipMixer.stopAllAction();
      this.clipMixer = null;
    }
    this.clipAction = null;
    this.clipName = null;
    this.idleToken = null;
    this.clipWeight = 0;
    this.clipPhase = 'in';
    this.clipFadeOutSec = null;
    this.clipLoops = 1;
    this.clipElapsed = 0;
    this.clipRotTargets = [];
    this.clipPosTargets = [];
    this.clipWeightTargets = [];
    this.pendingClip = null;
    this.lookAtProxy = null;
  }

  // Коэффициенты сглаживания в конфиге заданы «на кадр при 30 FPS». Пересчитываем их
  // на прошедшее время, чтобы темп движений был одинаковым при 30, 60 и 120 FPS.
  private perFrame(alpha: number): number {
    return 1 - Math.pow(1 - alpha, this.frameStep);
  }

  // Многие VRM экспортируются с линейной фильтрацией без mipmap-уровней, и текстура 2048,
  // нарисованная мелко, рябит. Вырезанным краям (волосы, ткань) включаем alpha to coverage,
  // но только на непрозрачном холсте: на прозрачном он дал бы полупрозрачные пиксели
  // и светлую кайму на фоне рабочего стола.
  private refineMaterials(model: THREE.Object3D): void {
    const anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    const seen = new Set<THREE.Texture>();
    let mipmapped = 0;
    model.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh) return;
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const uniforms = (material as THREE.ShaderMaterial).uniforms ?? {};
        const values = [
          ...Object.values(material),
          ...Object.values(uniforms).map((uniform) => uniform?.value as unknown),
        ];
        for (const value of values) {
          const texture = value as THREE.Texture | null;
          if (!texture?.isTexture || seen.has(texture)) continue;
          seen.add(texture);
          texture.anisotropy = anisotropy;
          const compressed = (texture as THREE.CompressedTexture).isCompressedTexture;
          if (!compressed && texture.minFilter === THREE.LinearFilter) {
            texture.minFilter = THREE.LinearMipmapLinearFilter;
            texture.generateMipmaps = true;
            mipmapped++;
          }
          texture.needsUpdate = true;
        }
        if (!this.transparent && material.alphaTest > 0 && !material.transparent) {
          material.alphaToCoverage = true;
          material.needsUpdate = true;
        }
      }
    });
    console.log(
      `[AvatarEngine] Textures: ${seen.size}, mipmaps added: ${mipmapped}, anisotropy ${anisotropy}, pixel ratio ${this.renderer.getPixelRatio()} (screen ${window.devicePixelRatio})`,
    );
  }

  // ============================================
  // ГЛАВНЫЙ ЦИКЛ
  // ============================================
  private get renderPixelRatio(): number {
    if (this.qualityLevel >= 1) return Math.min(window.devicePixelRatio, 1);
    const { minPixelRatio, maxPixelRatio } = this.config.render;
    return Math.min(Math.max(window.devicePixelRatio, minPixelRatio), maxPixelRatio);
  }

  private applyQualityDowngrade(level: number): void {
    if (level === 1) {
      // Новое ограничение плотности применится в этом же кадре.
      console.warn('[AvatarEngine] Adaptive quality: pixelRatio → 1.0');
    } else if (level === 2) {
      // Полное отключение теней. Переключение shadowMap.enabled в рантайме
      // требует перекомпиляции затронутых материалов — иначе последняя тень
      // остаётся «примороженной» на модели.
      this.renderer.shadowMap.enabled = false;
      this.refs.model?.traverse((child) => {
        if (!(child as THREE.Mesh).isMesh) return;
        const material = (child as THREE.Mesh).material;
        const mats = Array.isArray(material) ? material : [material];
        mats.forEach((m) => {
          if (m) m.needsUpdate = true;
        });
      });
      console.warn('[AvatarEngine] Adaptive quality: shadows OFF');
    }
  }

  private updateAvatar(now: number, dt: number): void {
    // Не больше 0,1 с: после паузы поза возвращается плавно, без скачка.
    this.frameStep = Math.min(dt, 0.1) * 30;
    if (this.idleToken || ((this.body || this.interaction) && this.clipAction))
      this.restoreClipBase();
    this.interaction?.restore();
    this.body?.restore();
    this.mouth?.restoreNamed();
    this.updateJaw(dt);
    this.updateBlink(now);
    this.updateBreathing(dt);
    this.updateMicroExpressions(dt);
    this.updateIdlePose(dt);
    this.updateHandPose(); // расслабленные пальцы — статичная цель, slerp как у рук
    this.updateSpeechMotion(dt);
    this.updateListeningReaction();
    this.updateHeadIdleDrift(dt); // «тихий» дрейф головы; после listen (нужен свежий listenEnv)
    this.updateHead(); // суммирует дельты головы (речь + слушание + idle-дрейф), пишет 1 раз
    this.updateEyeSaccades(now);
    const interacting = this.interaction?.active;
    if (interacting) this.stopIdleAnimation();
    if (this.body) {
      try {
        const enabled = !this.editMode && this.getAnimationSettings?.()?.openAniGesturesEnabled;
        const attention = this.audio.getUserAttention();
        const busy =
          attention !== 'none' || this.audio.isSpeaking() || this.audio.isConversationBusy?.();
        this.body.apply(
          enabled ? (this.audio.getSpeechPosition?.() ?? null) : null,
          dt,
          enabled && !this.clipAction && !this.interaction?.blocksSteps ? this.camera : undefined,
          attention === 'voice' ? 'listening' : busy ? 'busy' : 'idle',
        );
      } catch {
        this.body.dispose();
        this.body = undefined;
        console.warn('[AvatarEngine] Gesture layer failed');
      }
    }
    if (interacting) this.interaction?.apply(dt, this.camera, this.body?.weight ?? 0);
    // Клип-слой строго ПОСЛЕ процедурных писателей (снапшот их позы) и ПЕРЕД
    // vrm.update (нормализованные кости → raw + spring-физика).
    this.updateClipLayer(dt);
    this.reportIdleAvailability();

    // Обновление VRM (обязан вызываться каждый кадр)
    if (this.refs.vrm) {
      this.refs.vrm.update(dt);
      this.mouth?.applyNamed();
    }
  }

  private animate = (): void => {
    if (this.disposed || this.paused) return;
    this.rafId = requestAnimationFrame(this.animate);
    const now = performance.now();

    // Эффективный кап кадров: вне фокуса окна тротлим жёстче (если внешний
    // держатель не говорит «фокус в другом окне приложения» — setExternalFocusHold).
    // dt (через clock.getDelta) прирастает только на обработанных кадрах, так что
    // скорость анимации от капа не зависит.
    let fpsCap = this.config.render.maxFPS;
    if (!this.windowFocused && !this.externalFocusHold && this.config.render.idleWhenUnfocused) {
      fpsCap = this.config.render.unfocusedFPS;
    }
    if (fpsCap) {
      const minDelta = 1000 / fpsCap;
      // Допуск — см. FRAME_CAP_TOLERANCE_MS (ровный шаг кадров вместо 2-1-3).
      if (now - this.lastFrameTime < minDelta - FRAME_CAP_TOLERANCE_MS) return;
      // Продвигаемся целыми шагами (аккумулятор), чтобы капы, не делящие частоту
      // дисплея нацело (например, 24 на 60 Гц), держались близко к цели, а не
      // квантовались вниз. Кламп — если сильно отстали (например, фоновая вкладка).
      this.lastFrameTime += minDelta;
      if (now - this.lastFrameTime > minDelta) this.lastFrameTime = now;
    }

    const dt = this.clock.getDelta();

    // Тротлинг теней: помечаем shadow map на обновление с частотой shadowUpdateFPS.
    if (this.config.render.shadowThrottle && this.renderer.shadowMap.enabled) {
      if (now - this.lastShadowTime >= 1000 / this.config.render.shadowUpdateFPS) {
        this.renderer.shadowMap.needsUpdate = true;
        this.lastShadowTime = now;
      }
    }

    this.fpsFrames++;
    const fpsWindowMs = now - this.fpsLastTime;
    if (fpsWindowMs >= 500) {
      this.currentFps = Math.round(this.fpsFrames / (fpsWindowMs / 1000));
      this.fpsFrames = 0;
      this.fpsLastTime = now;

      // Адаптивное качество: судим только в фокусе и с загруженной моделью
      // (вне фокуса FPS занижен намеренно и триггерить даунгрейд не должен).
      if (
        this.config.render.adaptiveQuality &&
        this.state.loaded &&
        this.windowFocused &&
        this.qualityLevel < MAX_QUALITY_LEVEL
      ) {
        // Не судим: грейс после загрузки модели (adaptiveGraceSec — прогрев даёт
        // временную просадку) ИЛИ аномально длинное окно замера (>2с = единичный
        // hitch: GC, компиляция шейдеров, непредусмотренный шов цикла). Аномальное
        // окно читается как «низкий FPS», не являясь им, а разрыв непрерывности
        // обесценивает взведённый lowFpsSince — замер перезапускается. Страховка
        // класса бага «замер пережил разрыв» в дополнение к точечным сбросам
        // resetFpsMeasurement() на известных швах (пауза/фокус/загрузка).
        if (now < this.adaptiveGraceUntil || fpsWindowMs > 2000) {
          this.lowFpsSince = 0;
        } else {
          // Запас 0.85: на 60 Гц экране кап 24 реально читается как ~22-23 —
          // даунгрейдим только на настоящем дефиците, не на джиттере капа.
          const target = this.config.render.adaptiveTargetFPS;
          if (this.currentFps > 0 && this.currentFps < target * 0.85) {
            if (!this.lowFpsSince) {
              this.lowFpsSince = now;
            } else if (now - this.lowFpsSince > this.config.render.adaptiveSustainSec * 1000) {
              // Ниже цели непрерывно adaptiveSustainSec → один шаг качества вниз.
              this.applyQualityDowngrade(++this.qualityLevel);
              this.lowFpsSince = 0;
            }
          } else {
            this.lowFpsSince = 0;
          }
        }
      }
    }

    // Меняем буфер после проверки FPS, чтобы отрисовать его в этом же кадре.
    const aspect = this.viewport.apply(this.renderPixelRatio);
    if (aspect !== undefined) {
      this.camera.aspect = aspect;
      this.camera.updateProjectionMatrix();
      this.frameCameraNeutral();
    }

    if (this.state.loaded) this.updateAvatar(now, dt);

    this.renderer.render(this.scene, this.camera);
    if (this.state.loaded && this.refs.vrm && this.refs.model) {
      this.callbacks.onAfterRender?.(
        this.renderer.getContext(),
        this.camera,
        this.refs.vrm.humanoid,
        this.renderer,
        this.refs.model,
      );
    }
  };

  // ============================================
  // КАДРИРОВАНИЕ ПОСЛЕ ИЗМЕНЕНИЯ РАЗМЕРА
  // ============================================

  // Кадрирование с временно сброшенными поворотом/смещением модели: база камеры
  // должна считаться по нейтральной позе, чтобы фрейминг не «съедал» пользовательский
  // transform. Масштаб сюда не входит — он живёт на камере и накладывается ПОСЛЕ
  // фрейминга (applyCameraDolly в конце frameCamera).
  private frameCameraNeutral(): void {
    const model = this.refs.model;
    if (!model) return;
    const root = this.refs.modelRoot;
    if (!root) {
      this.frameCamera(model);
      return;
    }
    root.rotation.set(0, 0, 0);
    if (this.refs.basePivot) root.position.copy(this.refs.basePivot);
    root.updateMatrixWorld(true);
    this.frameCamera(model);
    this.applyUserTransform();
    // Сразу вернуть мировые матрицы к фактической позе. Без этого до следующего
    // рендера весь скелет остаётся в «нейтральных» мировых координатах, и spring-
    // физика (волосы/юбка) воспринимает возврат transform как телепорт модели —
    // рывок при каждом заходе на Home с ненулевым пользовательским transform
    // (RO стреляет при появлении контейнера → resize → этот перефрейминг).
    root.updateMatrixWorld(true);
  }

  // ============================================
  // ОСВОБОЖДЕНИЕ РЕСУРСОВ (dispose)
  // ============================================
  // Полное освобождение: останавливает цикл, снимает слушатели, чистит сцену и
  // GPU-ресурсы, удаляет канвас из контейнера. После dispose() движок мёртв —
  // для нового аватара создаётся новый инстанс.
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.loadToken++;

    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    window.removeEventListener('focus', this.handleFocus);
    window.removeEventListener('blur', this.handleBlur);

    this.detachEditListeners();
    this.interaction?.reset();
    this.interaction = undefined;
    this.body?.dispose();
    this.body = undefined;
    this.mouth?.reset();
    this.mouth = undefined;
    this.usingFormants = false;
    this.teardownClipLayer();
    this.vrmaCache.clear();

    if (this.refs.model) {
      VRMUtils.deepDispose(this.refs.model);
      this.refs.model = null;
      this.refs.vrm = null;
    }
    if (this.refs.modelRoot) {
      this.scene.remove(this.refs.modelRoot);
      this.refs.modelRoot = null;
      this.refs.basePivot = null;
    }

    this.ktx2Loader.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

// Фабрика — удобный вход для хостов без `new` (React useEffect, Vue onMounted).
export function createAvatarEngine(
  container: HTMLElement,
  options: AvatarEngineOptions = {},
): AvatarEngine {
  return new AvatarEngine(container, options);
}

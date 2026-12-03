// MotionCompareCapture.cs  (위치: Assets/Editor/)
//
// 메뉴 Tools > Motion Compare Capture 를 누르면 BlazePose 장면의 캐릭터에
// raw / provided(target) / enhanced CSV를 "같은 카메라, 같은 프레임"으로 재생해
// 3칸 비교 영상(mp4), 사진(png), 발 높이 기록(csv)을 저장한다.
//
// - 리타게팅은 기존 코드(BlazeDataExtraction.UpdateBlazePose)를 그대로 사용한다.
// - CSV는 여기서 직접 읽으며 평활화를 적용하지 않는다.
// - 장면은 저장하지 않고, 끝나면 다시 불러와 원래 상태로 되돌린다.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.Collections;
using UnityEditor;
using UnityEditor.Media;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class MotionCompareCapture
{
    const string Title = "Motion Compare Capture";
    const string ScenePath = "Assets/Scenes/BlazePose.unity";

    const int PanelWidth = 960;          // 한 칸의 크기
    const int PanelHeight = 720;
    const float MinDistance = 10f;       // 원래 장면 카메라와 같은 거리
    const float SideMargin = 1.5f;       // 화면 좌우 여백 (Unity 단위)
    const float TopMargin = 1.0f;        // 화면 위 여백 (Unity 단위)

    // 화면 왼쪽부터: 원본 / 제공 후처리 / 개선 후처리
    static readonly string[] Variants = { "raw", "target", "enhanced" };

    class Clip
    {
        public string name;
        public int fpsNumerator;
        public int fpsDenominator;
        public int[] stills;     // 사진으로도 저장할 프레임 번호
    }

    static readonly Clip[] Clips =
    {
        new Clip { name = "fencing_lunge_01", fpsNumerator = 25, fpsDenominator = 1,
                   stills = new[] { 0, 115, 230, 345 } },
        new Clip { name = "high_jump_01", fpsNumerator = 25, fpsDenominator = 1,
                   stills = new[] { 30, 45, 90, 130, 160 } },
        new Clip { name = "weightlifting_snatch_01", fpsNumerator = 30000, fpsDenominator = 1001,
                   stills = new[] { 40, 150, 300, 420, 565 } },
    };

    [MenuItem("Tools/Motion Compare Capture")]
    static void Run()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorUtility.DisplayDialog(Title, "Play 모드를 끈 뒤 다시 실행하세요.", "확인");
            return;
        }

        // 1) 입력 CSV 폴더 찾기
        string projectDir = Directory.GetParent(Application.dataPath).FullName;
        string dataDir = Path.GetFullPath(Path.Combine(
            projectDir, "../../AI_ML_Python_Final/final_project/data/processed"));
        if (!Directory.Exists(dataDir))
        {
            dataDir = EditorUtility.OpenFolderPanel("data/processed 폴더를 선택하세요", projectDir, "");
            if (string.IsNullOrEmpty(dataDir)) return;
        }

        foreach (Clip clip in Clips)
        {
            foreach (string variant in Variants)
            {
                string path = CsvPath(dataDir, clip, variant);
                if (!File.Exists(path))
                {
                    EditorUtility.DisplayDialog(Title, "CSV 파일이 없습니다:\n" + path, "확인");
                    return;
                }
            }
        }

        if (!File.Exists(Path.Combine(projectDir, ScenePath)))
        {
            EditorUtility.DisplayDialog(Title, "장면 파일이 없습니다: " + ScenePath, "확인");
            return;
        }

        // 2) 저장하지 않은 작업이 있으면 먼저 저장할지 묻기
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        string previousScene = SceneManager.GetActiveScene().path;

        string outDir = Path.GetFullPath(Path.Combine(dataDir, "../../outputs/unity"));
        Directory.CreateDirectory(outDir);

        bool asyncShader = ShaderUtil.allowAsyncCompilation;
        GameObject cameraObject = null;
        RenderTexture renderTarget = null;
        RenderTexture resolved = null;
        Texture2D frameTexture = null;
        BlazePoseSkeletonBuilder builder = null;
        bool cancelled = false;

        try
        {
            ShaderUtil.allowAsyncCompilation = false;   // 첫 프레임이 임시 색으로 찍히는 것을 방지
            Scene scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);

            BlazeDataExtraction player = FindInScene<BlazeDataExtraction>(scene);
            if (player == null) throw new Exception("장면에서 BlazeDataExtraction을 찾지 못했습니다.");

            Actor character = player.Character;
            if (character == null) throw new Exception("BlazeDataExtraction의 Character가 비어 있습니다.");

            Animator animator = character.GetComponentInChildren<Animator>();
            if (animator == null || !animator.isHuman)
                throw new Exception("Character에 Humanoid Animator가 없습니다.");

            Camera sceneCamera = FindMainCamera(scene);
            if (sceneCamera == null) throw new Exception("Main Camera를 찾지 못했습니다.");

            // 3) 기존 코드와 같은 방식으로 본 매핑과 T-pose 기준 저장
            builder = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
            builder.BuildHumanoidMapping(character, animator);
            if (builder.boneMap.Count < 15)
                throw new Exception("본 매핑이 부족합니다: " + builder.boneMap.Count + "개");
            player.CaptureRestPose(builder);

            Transform hips = animator.GetBoneTransform(HumanBodyBones.Hips);
            if (character.Bones.Length < 3 || character.Bones[2].Transform != hips)
                Debug.LogWarning("[" + Title + "] Bones[2]가 Hips가 아닙니다. 루트 위치를 확인하세요.");

            Transform[] logBones =
            {
                hips,
                animator.GetBoneTransform(HumanBodyBones.LeftFoot),
                animator.GetBoneTransform(HumanBodyBones.RightFoot),
                animator.GetBoneTransform(HumanBodyBones.LeftToes),
                animator.GetBoneTransform(HumanBodyBones.RightToes),
            };
            string restHeights = HeightText(logBones);   // 캐릭터가 서 있을 때(T-pose)의 높이

            // 4) 캐릭터와 경기장(World)만 보이게 하고, 뼈대 그리기는 끄기
            foreach (GameObject root in scene.GetRootGameObjects())
            {
                bool isWorld = root.name.StartsWith("World");
                foreach (Renderer r in root.GetComponentsInChildren<Renderer>(true))
                {
                    if (!isWorld && !r.transform.IsChildOf(character.transform)) r.enabled = false;
                }
                foreach (Actor a in root.GetComponentsInChildren<Actor>(true))
                {
                    a.DrawRoot = a.DrawSkeleton = a.DrawTransforms = false;
                    a.DrawVelocities = a.DrawAccelerations = a.DrawForces = a.DrawHistory = false;
                }
            }

            // 한 에디터 프레임 안에서 여러 번 렌더링해도 메시가 갱신되도록 설정
            foreach (SkinnedMeshRenderer smr in character.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                smr.forceMatrixRecalculationPerRender = true;
                smr.updateWhenOffscreen = true;
            }

            // 5) 캡처용 카메라 (장면 카메라 설정 복사)
            renderTarget = new RenderTexture(PanelWidth, PanelHeight, 24,
                RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            renderTarget.antiAliasing = 4;
            resolved = new RenderTexture(PanelWidth, PanelHeight, 0,
                RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            frameTexture = new Texture2D(PanelWidth * 3, PanelHeight, TextureFormat.RGBA32, false);

            cameraObject = new GameObject("MotionCompareCamera");
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.CopyFrom(sceneCamera);
            camera.enabled = false;
            camera.targetTexture = renderTarget;
            camera.aspect = (float)PanelWidth / PanelHeight;

            var log = new StringBuilder();
            log.AppendLine("human_size_scale=" + Num(player.human_size_scale));
            log.AppendLine("tpose hips,leftFoot,rightFoot,leftToe,rightToe = " + restHeights);

            // 6) 영상별 캡처
            foreach (Clip clip in Clips)
            {
                var data = new Vector3[Variants.Length][][];
                int frames = int.MaxValue;
                for (int v = 0; v < Variants.Length; v++)
                {
                    data[v] = ReadCsv(CsvPath(dataDir, clip, Variants[v]));
                    frames = Mathf.Min(frames, data[v].Length);
                }

                FrameCamera(camera, sceneCamera, data, player.human_size_scale);
                log.AppendLine(clip.name + " frames=" + frames + " camera=" +
                    Num(camera.transform.position.x) + "," +
                    Num(camera.transform.position.y) + "," +
                    Num(camera.transform.position.z));

                var heights = new StringBuilder();
                heights.AppendLine("variant,frame,hips_y,left_foot_y,right_foot_y,left_toe_y,right_toe_y");

                var h264 = new H264EncoderAttributes
                {
                    gopSize = 25,
                    numConsecutiveBFrames = 2,
                    profile = VideoEncodingProfile.H264High
                };
                var video = new VideoTrackEncoderAttributes(h264)
                {
                    frameRate = new MediaRational(clip.fpsNumerator, clip.fpsDenominator),
                    width = PanelWidth * 3,
                    height = PanelHeight,
                    targetBitRate = 12000000
                };

                string videoPath = Path.Combine(outDir, clip.name + "_unity.mp4");
                using (var encoder = new MediaEncoder(videoPath, video))
                {
                    for (int f = 0; f < frames; f++)
                    {
                        for (int v = 0; v < Variants.Length; v++)
                        {
                            player.UpdateBlazePose(builder, data[v][f]);
                            camera.Render();
                            Graphics.Blit(renderTarget, resolved);
                            RenderTexture.active = resolved;
                            frameTexture.ReadPixels(new Rect(0, 0, PanelWidth, PanelHeight),
                                v * PanelWidth, 0, false);
                            heights.AppendLine(Variants[v] + "," + f + "," + HeightText(logBones));
                        }
                        RenderTexture.active = null;

                        MakeOpaque(frameTexture);
                        frameTexture.Apply(false);

                        if (!encoder.AddFrame(frameTexture))
                            throw new Exception("영상 프레임 저장 실패: " + clip.name + " " + f);

                        if (Array.IndexOf(clip.stills, f) >= 0)
                        {
                            string png = Path.Combine(outDir,
                                clip.name + "_unity_f" + f.ToString("D4") + ".png");
                            File.WriteAllBytes(png, frameTexture.EncodeToPNG());
                        }

                        if (EditorUtility.DisplayCancelableProgressBar(Title,
                                clip.name + "  " + (f + 1) + " / " + frames, (f + 1f) / frames))
                        {
                            cancelled = true;
                            break;
                        }
                    }
                }

                File.WriteAllText(Path.Combine(outDir, clip.name + "_unity_heights.csv"),
                    heights.ToString());
                if (cancelled) break;
            }

            log.AppendLine(cancelled ? "cancelled" : "done");
            File.WriteAllText(Path.Combine(outDir, "capture_log.txt"), log.ToString());
        }
        catch (Exception e)
        {
            Debug.LogException(e);
            File.WriteAllText(Path.Combine(outDir, "capture_error.txt"), e.ToString());
            EditorUtility.ClearProgressBar();
            EditorUtility.DisplayDialog(Title, "실패했습니다.\n" + e.Message, "확인");
            return;
        }
        finally
        {
            // 7) 정리하고 장면을 저장 없이 다시 불러오기
            EditorUtility.ClearProgressBar();
            RenderTexture.active = null;
            ShaderUtil.allowAsyncCompilation = asyncShader;
            if (cameraObject != null) UnityEngine.Object.DestroyImmediate(cameraObject);
            if (renderTarget != null) UnityEngine.Object.DestroyImmediate(renderTarget);
            if (resolved != null) UnityEngine.Object.DestroyImmediate(resolved);
            if (frameTexture != null) UnityEngine.Object.DestroyImmediate(frameTexture);
            if (builder != null) UnityEngine.Object.DestroyImmediate(builder);
            EditorSceneManager.OpenScene(
                string.IsNullOrEmpty(previousScene) ? ScenePath : previousScene,
                OpenSceneMode.Single);
        }

        EditorUtility.DisplayDialog(Title,
            (cancelled ? "중간에 취소했습니다.\n" : "완료했습니다.\n") + outDir, "확인");
        EditorUtility.RevealInFinder(Path.Combine(outDir, "capture_log.txt"));
    }

    // ---------------------------------------------------------------

    static string CsvPath(string dir, Clip clip, string variant)
    {
        return Path.Combine(dir, clip.name + "_" + variant + ".csv");
    }

    // CSV: frame,landmark,x,y,z,visibility
    static Vector3[][] ReadCsv(string path)
    {
        string[] lines = File.ReadAllLines(path);
        var frames = new List<Vector3[]>();
        for (int i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i])) continue;
            string[] c = lines[i].Split(',');
            int frame = int.Parse(c[0], CultureInfo.InvariantCulture);
            int joint = int.Parse(c[1], CultureInfo.InvariantCulture);
            while (frames.Count <= frame) frames.Add(new Vector3[33]);
            frames[frame][joint] = new Vector3(
                float.Parse(c[2], CultureInfo.InvariantCulture),
                float.Parse(c[3], CultureInfo.InvariantCulture),
                float.Parse(c[4], CultureInfo.InvariantCulture));
        }
        return frames.ToArray();
    }

    // 세 가지 데이터의 전체 동작이 한 칸에 들어오도록 카메라 위치를 정한다.
    // (영상 하나 안에서는 고정, 세 칸 모두 같은 카메라)
    static void FrameCamera(Camera camera, Camera sceneCamera, Vector3[][][] data, float scale)
    {
        float minX = float.MaxValue, maxX = float.MinValue;
        float maxY = float.MinValue, maxZ = float.MinValue;
        foreach (Vector3[][] sequence in data)
        {
            foreach (Vector3[] pose in sequence)
            {
                foreach (Vector3 q in pose)
                {
                    // BlazeDataExtraction.ConvertBlazeToUnity 와 같은 좌표 변환
                    Vector3 p = new Vector3(-q.x, q.y, -q.z) * scale;
                    minX = Mathf.Min(minX, p.x);
                    maxX = Mathf.Max(maxX, p.x);
                    maxY = Mathf.Max(maxY, p.y);
                }
                float hipZ = -(pose[23].z + pose[24].z) * 0.5f * scale;
                maxZ = Mathf.Max(maxZ, hipZ);
            }
        }

        float tanVertical = Mathf.Tan(sceneCamera.fieldOfView * 0.5f * Mathf.Deg2Rad);
        float tanHorizontal = tanVertical * camera.aspect;
        float height = sceneCamera.transform.position.y;
        float distance = Mathf.Max(MinDistance,
            Mathf.Max(((maxX - minX) * 0.5f + SideMargin) / tanHorizontal,
                      (maxY + TopMargin - height) / tanVertical));

        camera.transform.position = new Vector3((minX + maxX) * 0.5f, height, maxZ + distance);
        camera.transform.rotation = Quaternion.Euler(0f, 180f, 0f);
    }

    static void MakeOpaque(Texture2D texture)
    {
        NativeArray<Color32> pixels = texture.GetRawTextureData<Color32>();
        for (int i = 0; i < pixels.Length; i++)
        {
            Color32 c = pixels[i];
            c.a = 255;
            pixels[i] = c;
        }
    }

    static string HeightText(Transform[] bones)
    {
        var parts = new string[bones.Length];
        for (int i = 0; i < bones.Length; i++)
            parts[i] = bones[i] != null ? Num(bones[i].position.y) : "";
        return string.Join(",", parts);
    }

    static string Num(float value)
    {
        return value.ToString("0.####", CultureInfo.InvariantCulture);
    }

    static T FindInScene<T>(Scene scene) where T : Component
    {
        foreach (GameObject root in scene.GetRootGameObjects())
        {
            T found = root.GetComponentInChildren<T>(true);
            if (found != null) return found;
        }
        return null;
    }

    static Camera FindMainCamera(Scene scene)
    {
        foreach (GameObject root in scene.GetRootGameObjects())
        {
            foreach (Camera c in root.GetComponentsInChildren<Camera>(false))
            {
                if (c.CompareTag("MainCamera")) return c;
            }
        }
        return null;
    }
}

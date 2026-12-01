using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LoraForge.Core;

/// <summary>
/// Saves and loads complete LoRA Forge session/project profiles (.loraforge.json)
/// so dataset paths, curation toggles, auto-caption settings, and CUDA/TPU configs persist cleanly.
/// </summary>
public static class ProjectProfileStore
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        Converters = { new JsonStringEnumConverter() }
    };

    /// <summary>Writes a project file to disk as formatted JSON.</summary>
    public static void Save(string filePath, LoraForgeProjectFile project)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        ArgumentNullException.ThrowIfNull(project);

        string fullPath = Path.GetFullPath(filePath);
        string? dir = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        var stamped = project with { SavedAtUtc = DateTimeOffset.UtcNow };
        string json = JsonSerializer.Serialize(stamped, SerializerOptions).Replace("\r\n", "\n") + "\n";
        File.WriteAllText(fullPath, json, Utf8NoBom);
    }

    /// <summary>Loads a saved .loraforge.json project file from disk.</summary>
    public static LoraForgeProjectFile Load(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fullPath = Path.GetFullPath(filePath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"Project profile not found: {fullPath}");
        }

        string json = File.ReadAllText(fullPath);
        LoraForgeProjectFile? loaded = JsonSerializer.Deserialize<LoraForgeProjectFile>(json, SerializerOptions);
        if (loaded is null)
        {
            throw new InvalidDataException($"Failed to parse LoRA Forge project file: {fullPath}");
        }
        return loaded;
    }
}

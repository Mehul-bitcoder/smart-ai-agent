import React from "react";
import { ExternalLink, ArrowRight } from "lucide-react";

interface CompactBlogReferenceProps {
  blog: {
    title: string;
    url?: string;
    source?: string;
  };
  onClick?: () => void;
  className?: string;
}

const CompactBlogReference: React.FC<CompactBlogReferenceProps> = ({
  blog,
  onClick,
  className = "",
}) => {
  // Helper function to clean title
  const cleanTitle = (title: string) => {
    if (!title) return "Design Tips & Ideas";

    // Remove common verbose prefixes
    let cleanTitle = title
      .replace(/Beautifulhomes\s+Asianpaints\s+Com\s+Blogs?/gi, "")
      .replace(/Asianpaints\s+Com\s+Blogs?/gi, "")
      .replace(/\.Html?$/gi, "")
      .replace(/[-_]/g, " ")
      .replace(/\s+/g, " ")
      .trim();

    // Capitalize properly
    cleanTitle = cleanTitle.replace(/\b\w/g, (l) => l.toUpperCase());

    // Limit length
    if (cleanTitle.length > 50) {
      cleanTitle = cleanTitle.substring(0, 47) + "...";
    }

    return cleanTitle || "Design Tips & Ideas";
  };

  // Helper function to truncate URL
  const truncateUrl = (url: string) => {
    if (!url) return "";
    try {
      const urlObj = new URL(url);
      const domain = urlObj.hostname;
      const path = urlObj.pathname;
      const truncatedPath =
        path.length > 25 ? path.substring(0, 25) + "..." : path;
      return `${domain}${truncatedPath}`;
    } catch {
      return url.length > 35 ? url.substring(0, 35) + "..." : url;
    }
  };

  const handleClick = () => {
    if (onClick) {
      onClick();
    } else if (blog.url) {
      window.open(blog.url, "_blank");
    }
  };

  return (
    <div
      className={`bg-white dark:bg-gray-800 rounded-lg p-3 border border-gray-200 dark:border-gray-700 hover:shadow-sm transition-all duration-200 ${className}`}
    >
      <div className="flex items-center justify-between">
        <div className="flex-1 min-w-0">
          {/* Clean Title */}
          <h5 className="font-medium text-gray-800 dark:text-gray-100 text-sm mb-1 truncate">
            {cleanTitle(blog.title)}
          </h5>

          {/* Truncated URL */}
          {blog.url && (
            <div className="flex items-center space-x-1 text-xs text-gray-500 dark:text-gray-400">
              <ExternalLink className="w-3 h-3 flex-shrink-0" />
              <span className="truncate">{truncateUrl(blog.url)}</span>
            </div>
          )}
        </div>

        {/* Read Button */}
        <button
          onClick={handleClick}
          className="ml-3 inline-flex items-center space-x-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:text-blue-700 dark:hover:text-blue-300 transition-colors px-2 py-1 rounded hover:bg-blue-50 dark:hover:bg-blue-900/20 flex-shrink-0"
        >
          <span>Read</span>
          <ArrowRight className="w-3 h-3" />
        </button>
      </div>
    </div>
  );
};

export default CompactBlogReference;

#include <algorithm>
#include <sstream>

#include "filesystem/directory_op.h"

namespace chfs {

/**
 * Some helper functions
 */
auto string_to_inode_id(std::string &data) -> inode_id_t {
  std::stringstream ss(data);
  inode_id_t inode;
  ss >> inode;
  return inode;
}

auto inode_id_to_string(inode_id_t id) -> std::string {
  std::stringstream ss;
  ss << id;
  return ss.str();
}

// {Your code here}
auto dir_list_to_string(const std::list<DirectoryEntry> &entries)
    -> std::string {
  std::ostringstream oss;
  usize cnt = 0;
  for (const auto &entry : entries) {
    oss << entry.name << ':' << entry.id;
    if (cnt < entries.size() - 1) {
      oss << '/';
    }
    cnt += 1;
  }
  return oss.str();
}

// {Your code here}
auto append_to_directory(std::string src, std::string filename, inode_id_t id)
    -> std::string {

  // TODO: Implement this function.
  //       Append the new directory entry to `src`.
  auto id_str = inode_id_to_string(id);
  if (!src.empty()) {
    src = src + '/' + filename + ':' + id_str;
  } else {
    src = filename + ':' + id_str;
  }
  
  return src;
}

// {Your code here}
void parse_directory(std::string &src, std::list<DirectoryEntry> &list) {

  // TODO: Implement this function.
  list.clear();
  if (src.empty()) {
    return;
  }
  std::istringstream iss(src);
  std::string token;
  while (std::getline(iss, token, '/')) {
    auto pos = token.find(':');
    if (pos != std::string::npos) {
      std::string name = token.substr(0, pos);
      std::string id_str = token.substr(pos + 1);
      inode_id_t id = string_to_inode_id(id_str);
      list.push_back(DirectoryEntry{name, id});
    }
  }

}

// {Your code here}
auto rm_from_directory(std::string src, std::string filename) -> std::string {

  auto res = std::string("");

  // TODO: Implement this function.
  //       Remove the directory entry from `src`.
  std::list<DirectoryEntry> list;
  parse_directory(src, list);
  list.remove_if([&filename](const DirectoryEntry &entry) {
    return entry.name == filename;
  });
  res = dir_list_to_string(list);

  return res;
}

/**
 * { Your implementation here }
 */
auto read_directory(FileOperation *fs, inode_id_t id,
                    std::list<DirectoryEntry> &list) -> ChfsNullResult {
  
  // TODO: Implement this function.
  std::vector<u8> content;
  content = fs->read_file(id).unwrap();
  std::string src(content.begin(), content.end());
  parse_directory(src, list);

  return KNullOk;
}

// {Your code here}
auto FileOperation::lookup(inode_id_t id, const char *name)
    -> ChfsResult<inode_id_t> {
  std::list<DirectoryEntry> list;

  // TODO: Implement this function.
  std::vector<u8> content;
  content = this->read_file(id).unwrap();
  std::string src(content.begin(), content.end());
  parse_directory(src, list);

  for (const auto &entry : list) {
    if (entry.name == name) {
      return ChfsResult<inode_id_t>(entry.id);
    }
  }

  return ChfsResult<inode_id_t>(ErrorType::NotExist);
}

// {Your code here}
auto FileOperation::mk_helper(inode_id_t id, const char *name, InodeType type)
    -> ChfsResult<inode_id_t> {

  // TODO:
  // 1. Check if `name` already exists in the parent.
  //    If already exist, return ErrorType::AlreadyExist.
  // 2. Create the new inode.
  // 3. Append the new entry to the parent directory.
  std::list<DirectoryEntry> list;
  std::vector<u8> content;
  content = this->read_file(id).unwrap();
  std::string src(content.begin(), content.end());
  parse_directory(src, list);

  for (const auto &entry : list) {
    if (entry.name == name) {
      return ChfsResult<inode_id_t>(ErrorType::AlreadyExist);
    }
  }

  auto res = this->alloc_inode(type);
  if (res.is_err()) {
    return ChfsResult<inode_id_t>(res.unwrap_error());
  }
  inode_id_t new_inode = res.unwrap();

  src = append_to_directory(src, std::string(name), new_inode);
  std::vector<u8> new_content(src.begin(), src.end());
  auto write_res = this->write_file(id, new_content);
  if (write_res.is_err()) {
    return ChfsResult<inode_id_t>(write_res.unwrap_error());
  }

  return ChfsResult<inode_id_t>(new_inode);
}

// {Your code here}
auto FileOperation::unlink(inode_id_t parent, const char *name)
    -> ChfsNullResult {

  // TODO: 
  // 1. Remove the file, you can use the function `remove_file`
  // 2. Remove the entry from the directory.
  std::list<DirectoryEntry> list;
  std::vector<u8> content;
  content = this->read_file(parent).unwrap();
  std::string src(content.begin(), content.end());
  parse_directory(src, list);

  inode_id_t target_inode = 0;
  bool found = false;
  for (const auto &entry : list) {
    if (entry.name == name) {
      target_inode = entry.id;
      found = true;
      break;
    }
  }
  if (found) {
    auto res = this->remove_file(target_inode);
    if (res.is_err()) {
      return ChfsNullResult(res.unwrap_error());
    }
    src = rm_from_directory(src, std::string(name));
    std::vector<u8> new_content(src.begin(), src.end());
    auto write_res = this->write_file(parent, new_content);
    if (write_res.is_err()) {
      return ChfsNullResult(write_res.unwrap_error());
    }
  } else {
    return ChfsNullResult(ErrorType::NotExist);
  }
  return KNullOk;
}

} // namespace chfs
